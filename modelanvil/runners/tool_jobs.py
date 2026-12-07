"""Budgeted tool chats: committed calls are replayed as results, never executed twice."""
import io
import json
import tempfile
import time
from django.db import transaction
from django.utils import timezone
from modelanvil.artifacts.models import Artifact
from modelanvil.budgets.models import BudgetPolicy,BudgetReservation,UsageEvent
from modelanvil.core.ids import uuid7
from modelanvil.core.models import IdempotencyKey
from modelanvil.core.privacy import project_policy
from modelanvil.identity.models import Tenant
from modelanvil.jobs.models import Job,JobAttempt,Worker
from modelanvil.runners.models import InferenceRequest,ToolApprovalRule
from modelanvil.runners.inference import runtime_input_identity,verified_artifact,copy_verified
from modelanvil.runners.model_catalog import _store
from modelanvil.runners import tool_runtime as runtime,tool_schema,mcp_connections as mcp,tool_sandbox
from modelanvil.runners.training.runtime import digest

TYPE='qualified_tool_chat'
UNIT='generated_tokens'
APPROVAL_MODES=('ask','auto')
APPROVAL_DECISIONS=('approve','always','deny')
APPROVAL_SECONDS=600
APPROVAL_POLL_SECONDS=1.0
DENIED='The person denied this tool call. Answer without its result, and say what you could not check.'
PYTHON={'type':'function','function':{'name':'python','description':'Execute bounded Python in a disposable offline sandbox. Print the result.',
    'parameters':{'type':'object','properties':{'code':{'type':'string','maxLength':4096}},'required':['code'],'additionalProperties':False}}}


def catalog(tenant,project,identifiers,code,plugin_tools=(),approval='auto'):
    if (not isinstance(identifiers,list) or len(identifiers)>3 or any(not isinstance(i,str) for i in identifiers)
            or len(set(identifiers))!=len(identifiers) or type(code) is not bool):raise ValueError('Select at most3 installed MCP targets and an explicit code grant.')
    offered=[];bindings={};servers={}
    for identifier in identifiers:
        listing=mcp.discover(identifier,tenant,project)
        if listing['server'].get('read_only') is not True and approval!='ask':
            raise ValueError(f"{listing['server']['name']} has tools that change data. Turn on Ask before each tool call to use it.")
        servers[identifier]={'catalog_digest':listing['result']['catalog_digest'],
            'configuration_signature':listing['configuration_signature'],'server':listing['server']}
        for name,item in listing['result']['tools'].items():
            if name in bindings or name=='python':raise ValueError('Selected MCP tool names conflict; select a distinct allowlist.')
            offered.append({'type':'function','function':{'name':name,'description':item.get('description',''), 'parameters':item['inputSchema']}})
            bindings[name]={'kind':'mcp','server_id':identifier}
    sandbox=None;plugins={}
    if code or plugin_tools:
        if not project_policy(tenant,project)['code_execution']:raise ValueError('An administrator must enable code execution in project Privacy first.')
        sandbox=tool_sandbox.available()
    if code:offered.append(PYTHON);bindings['python']={'kind':'python'}
    if plugin_tools:
        from modelanvil.plugins import registry as plugin_registry
        extra,extra_bindings,plugins=plugin_registry.catalog(tenant,project,list(plugin_tools))
        if set(extra_bindings)&set(bindings):raise ValueError('Selected plugin tool names conflict with other tools; select a distinct allowlist.')
        offered.extend(extra);bindings.update(extra_bindings)
    if not offered:raise ValueError('Select at least one permitted MCP target, plugin tool or the isolated Python tool.')
    tool_schema.tools(offered)
    value={'tools':offered,'bindings':bindings,'servers':servers,'sandbox':sandbox}
    if plugins:value['plugins']=plugins
    return value


@transaction.atomic
def queue(*,tenant,project,principal,version,prompt,max_tokens,targets,code,pool,policy_id,key,approval='auto',plugin_tools=()):
    if approval not in APPROVAL_MODES:raise ValueError('Select ask or auto tool approval.')
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>2048:raise ValueError('Use1–2048 prompt characters.')
    runtime.require_packages();plan=runtime.candidate_bundle(version,tenant,project.pk)
    tools=catalog(tenant,project.pk,targets,code,plugin_tools,approval);messages=[{'role':'user','content':prompt}]
    runtime.native_input(messages,tools['tools'],max_tokens)
    frozen={'model_id':str(version.model_version_id),'model_identity':runtime_input_identity(version),'plan':plan,
        'catalog':tools,'messages':messages,'max_tokens':max_tokens,'approval':approval,'build_digest':runtime.build_digest(),'accelerator':runtime.observed_device()}
    fingerprint=digest({'frozen':frozen,'pool':pool.pk,'policy_id':str(policy_id)})
    admission,created=IdempotencyKey.all_objects.select_for_update().get_or_create(tenant_id=tenant,principal=str(principal),
        http_method='POST',path=f'/tools/{project.pk}/jobs',key=key,defaults={'request_hash':fingerprint})
    if not created:
        if admission.request_hash!=fingerprint:raise ValueError('Idempotency key belongs to different tool inputs.')
        return InferenceRequest.all_objects.get(tenant_id=tenant,project=project,request_id=admission.response_body['request_id'])
    from modelanvil.jobs.setup import local_capacity_available
    workers=list(Worker.all_objects.filter(tenant_id=tenant,pool=pool,status__in=('available','busy')))
    if (str(pool.tenant_id)!=str(tenant) or pool.status!='active' or pool.result_egress!='envelope' or len(workers)!=1
            or not runtime.capable_worker(workers[0]) or not local_capacity_available(workers[0])):raise ValueError('Use one available exact CPU tools worker in an active envelope pool.')
    policy=BudgetPolicy.all_objects.filter(tenant_id=tenant,policy_id=policy_id,enabled=True,unit=UNIT,currency='').first()
    if policy is None:raise ValueError('Select an enabled generated_tokens quota without currency pricing.')
    job_id=uuid7();BudgetReservation.reserve(tenant_id=tenant,policy=policy,job_id=job_id,estimated_amount=9*max_tokens)
    record=InferenceRequest.all_objects.create(tenant_id=tenant,project=project,principal_id=str(principal),model_version=version,
        status='queued',input_digest=digest(frozen),configuration={'kind':TYPE,'job_id':str(job_id),'frozen':frozen,'trace':[],
            'messages':messages,'model_turns':0,'tool_calls':0,'charges':{}})
    Job.all_objects.create(tenant_id=tenant,project=project,job_id=job_id,pool=pool,name='Bounded CPU tool chat',max_attempts=3,
        payload={'type':TYPE,'request_id':str(record.request_id),'input_digest':record.input_digest},requirements={'slots':1,'tool_runtime':runtime.CONTRACT_DIGEST,'gpu_device':'cpu'})
    admission.response_body={'request_id':str(record.request_id)};admission.response_status=202;admission.completed_at=timezone.now();admission.save()
    return record


def owning_request(job,lock=False):
    qs=InferenceRequest.all_objects.select_related('model_version__tokenizer','project')
    if lock:qs=qs.select_for_update()
    record=qs.get(tenant_id=job.tenant_id,request_id=job.payload['request_id'])
    if (record.project_id!=job.project_id or record.configuration.get('kind')!=TYPE
            or record.configuration.get('job_id')!=str(job.job_id) or record.input_digest!=job.payload.get('input_digest')
            or digest(record.configuration['frozen'])!=record.input_digest):raise ValueError('Tool job ownership or immutable inputs changed.')
    return record


def current_inputs(record,job):
    frozen=record.configuration['frozen'];cat=frozen['catalog']
    if (not Tenant.objects.filter(pk=record.tenant_id,status='active').exists() or job.pool.result_egress!='envelope'
            or frozen['build_digest']!=runtime.build_digest() or frozen['accelerator']!=runtime.observed_device()
            or frozen['model_identity']!=runtime_input_identity(record.model_version)
            or frozen['plan']!=runtime.candidate_bundle(record.model_version,record.tenant_id,record.project_id)):
        raise ValueError('Tool source, model, code, project or egress changed.')
    for identifier,pin in cat['servers'].items():
        if mcp.resolve(identifier,record.tenant_id,record.project_id)['signature']!=pin['configuration_signature']:
            raise ValueError('MCP permissions or installed credentials changed.')
    if cat['sandbox'] and not project_policy(record.tenant_id,record.project_id)['code_execution']:raise ValueError('Code execution permission was revoked.')
    if cat.get('plugins'):
        from modelanvil.plugins import registry as plugin_registry
        plugin_registry.verify_pins(record.tenant_id,record.project_id,cat['plugins'])
    reservation=BudgetReservation.all_objects.select_for_update().get(tenant_id=job.tenant_id,job_id=job.job_id,state='reserved')
    policy=BudgetPolicy.all_objects.select_for_update().get(pk=reservation.policy_id,tenant_id=job.tenant_id)
    period,committed=BudgetReservation.current_commitment(policy)
    if (not policy.enabled or policy.unit!=UNIT or policy.currency or period!=reservation.period_start
            or committed>policy.limit_amount or reservation.estimated_amount!=9*frozen['max_tokens']):raise ValueError('Tool quota is no longer authorized.')
    return frozen


def live(context,*,retain_terminal_report=False):
    attempt=JobAttempt.all_objects.select_for_update().get(pk=context.attempt.pk)
    job=Job.all_objects.select_for_update().select_related('pool').get(pk=attempt.job_id)
    if (attempt.status!='running' or job.status!='running' or attempt.fencing_token!=context.fencing_token
            or job.fencing_token!=context.fencing_token or job.claimed_by_id!=attempt.worker_id or job.desired_action=='cancel' and not retain_terminal_report
            or not attempt.lease_expires_at or attempt.lease_expires_at<=timezone.now()):raise ValueError('Tool job cancelled or fenced out.')
    record=owning_request(job,lock=True)
    if not retain_terminal_report:current_inputs(record,job)
    return record,job


def gpu_claim_plan(job,worker):
    from modelanvil.device_admission import device_key,device_available
    record=owning_request(job,lock=True);frozen=current_inputs(record,job)
    if not runtime.capable_worker(worker) or not device_available('cpu'):raise ValueError('Exact physical CPU tools worker is unavailable.')
    return {'host_key':frozen['accelerator']['host_key'],'device_key':device_key('cpu')}


def _save(record,event=None,**changes):
    config=record.configuration
    if event:config={**config,'trace':[*config['trace'],event]}
    record.configuration={**config,**changes};record.save(update_fields=['configuration','updated_at'])


def _cancelled(context):
    if not context.heartbeat(progress=.5):return True
    try:
        with transaction.atomic():live(context)
    except (ValueError,KeyError,TypeError):return True
    return False


def binding_key(binding):
    if binding['kind']=='plugin':return f"plugin:{binding['plugin']}"
    return 'python' if binding['kind']=='python' else str(binding['server_id'])


def _approval(context,record,identifier,call,binding):
    """Ask the run's owner before dispatch when the run was admitted with approval=ask.

    Returns True to dispatch. A standing rule approves at once; no answer within
    APPROVAL_SECONDS counts as a denial. Every outcome is a committed trace event.
    """
    if record.configuration['frozen'].get('approval','auto')!='ask':return True
    if ToolApprovalRule.all_objects.filter(tenant_id=record.tenant_id,project_id=record.project_id,principal_id=record.principal_id,
            binding=binding_key(binding),tool_name=call['name']).exists():
        with transaction.atomic():
            record,job=live(context);_save(record,{'kind':'approval','id':identifier,'decision':'always','source':'rule'})
        return True
    with transaction.atomic():
        record,job=live(context);_save(record,{'kind':'approval_requested','id':identifier,'call':call},
            awaiting_approval={'id':identifier,'call':call,'binding':binding})
    deadline=time.monotonic()+APPROVAL_SECONDS
    while True:
        if _cancelled(context):raise ValueError('Tool job cancelled while waiting for approval.')
        with transaction.atomic():
            record,job=live(context);decision=record.configuration.get('approvals',{}).get(identifier)
            if decision in APPROVAL_DECISIONS or time.monotonic()>=deadline:
                decision=decision if decision in APPROVAL_DECISIONS else 'timeout'
                _save(record,{'kind':'approval','id':identifier,'decision':decision,'source':'timeout' if decision=='timeout' else 'person'},awaiting_approval=None)
                return decision in ('approve','always')
        time.sleep(APPROVAL_POLL_SECONDS)


@transaction.atomic
def decide(record,*,principal,call_id,decision):
    """Record the owner's answer for the call the run is waiting on."""
    if decision not in APPROVAL_DECISIONS:raise ValueError('Choose approve, always or deny.')
    record=InferenceRequest.all_objects.select_for_update().get(pk=record.pk)
    if str(principal)!=record.principal_id:raise PermissionError('Only the person who started this run can answer its tool requests.')
    waiting=record.configuration.get('awaiting_approval')
    if not waiting or waiting['id']!=call_id:raise ValueError('This run is not waiting for that tool call.')
    if decision=='always':
        ToolApprovalRule.all_objects.get_or_create(tenant_id=record.tenant_id,project_id=record.project_id,principal_id=record.principal_id,
            binding=binding_key(waiting['binding']),tool_name=waiting['call']['name'])
    record.configuration={**record.configuration,'approvals':{**record.configuration.get('approvals',{}),call_id:decision}}
    record.save(update_fields=['configuration','updated_at'])
    return record


def tool_executor(descriptor,context):
    if descriptor.get('payload',{}).get('type')!=TYPE:raise ValueError('This installed executor accepts typed tool chats only.')
    try:
        with transaction.atomic():
            record,job=live(context)
            if record.configuration.get('complete'):return
            if record.configuration.get('pending_call'):raise ValueError('A prior tool call has an unknown result and will not be replayed.')
            if record.configuration.get('awaiting_approval'):raise ValueError('A tool approval was interrupted; start a new run.')
            frozen=current_inputs(record,job)
        from modelanvil.device_admission import device_lease
        with device_lease('cpu',pass_descriptor=True) as fd,runtime.staged_files(frozen['plan']['files'],record.tenant_id,record.project_id) as directory:
            while True:
                with transaction.atomic():
                    record,job=live(context);config=record.configuration;turn=config['model_turns']
                    if turn>=3:raise ValueError('The bounded model turn/retry limit was reached.')
                    charge=f'{context.attempt.attempt_id}:{turn}';charges={**config['charges'],charge:{'tokens':frozen['max_tokens'],'basis':'unknown_inflight_upper_bound'}}
                    messages=config['messages'];_save(record,model_turns=turn+1,charges=charges)
                report=runtime.generate(directory,messages,frozen['catalog']['tools'],frozen['max_tokens'],cancelled=lambda:_cancelled(context),lease_descriptor=fd)
                with transaction.atomic():
                    record,job=live(context);charges=record.configuration['charges'];charges[charge]={'tokens':report['usage']['completion_tokens'],'basis':'verified_generated_tokens'}
                    _save(record,{'kind':'model','turn':turn,'input':json.loads(runtime.native_input(messages,frozen['catalog']['tools'],frozen['max_tokens'])),
                        'report':report},charges=charges)
                try:
                    if report['finish_reason']!='stop':raise ValueError('Length-limited native tool output is incomplete.')
                    reply=tool_schema.parse_reply(report['content'],frozen['catalog']['tools'])
                except ValueError:
                    with transaction.atomic():
                        record,job=live(context);_save(record,{'kind':'validation_failure','turn':turn,'reason':'Incomplete or invalid native tool reply; no dispatch.'},
                            messages=[*messages,{'role':'user','content':'The previous response failed tool validation. Return a complete native call using only the offered names and exact JSON arguments, or a plain final answer.'}])
                    continue
                if not reply['calls']:
                    if not reply['content'].strip():raise ValueError('Tool model produced no complete answer.')
                    with transaction.atomic():
                        record,job=live(context);_save(record,{'kind':'answer','turn':turn,'content':reply['content']},complete=True,answer=reply['content'])
                    return
                with transaction.atomic():
                    record,job=live(context)
                    if record.configuration['tool_calls']+len(reply['calls'])>2:raise ValueError('The bounded two-call limit was reached.')
                    ids=[f'call_{turn}_{i}' for i in range(len(reply['calls']))]
                    messages=[*messages,{'role':'assistant','content':'','tool_calls':[{'id':identifier,'type':'function','function':call} for identifier,call in zip(ids,reply['calls'])]}]
                    _save(record,messages=messages)
                for identifier,call in zip(ids,reply['calls']):
                    binding=frozen['catalog']['bindings'][call['name']]
                    if not _approval(context,record,identifier,call,binding):
                        with transaction.atomic():
                            record,job=live(context);messages=[*messages,{'role':'tool','tool_call_id':identifier,'name':call['name'],'content':json.dumps({'denied':True,'reason':DENIED})}]
                            _save(record,{'kind':'tool_denied','id':identifier,'name':call['name']},messages=messages)
                        continue
                    with transaction.atomic():
                        record,job=live(context);_save(record,{'kind':'tool_started','id':identifier,'call':call},pending_call=identifier,
                            tool_calls=record.configuration['tool_calls']+1)
                    if binding['kind']=='mcp':
                        server=binding['server_id'];pin=frozen['catalog']['servers'][server]
                        result=mcp.call(server,record.tenant_id,record.project_id,name=call['name'],arguments=call['arguments'],
                            catalog_digest=pin['catalog_digest'],configuration_signature=pin['configuration_signature'],cancelled=lambda:_cancelled(context),lease_descriptor=fd,
                            consequential_ok=frozen.get('approval')=='ask')
                        result.pop('configuration_signature',None)
                        okay=result['result'].get('is_error') is False
                        content=json.dumps(result['result'].get('structured_content') or result['result']['content'],allow_nan=False)
                    elif binding['kind']=='plugin':
                        from modelanvil.plugins import registry as plugin_registry
                        result=plugin_registry.run_tool(record.tenant_id,record.project_id,binding,call['name'],call['arguments'],
                            cancelled=lambda:_cancelled(context),lease_descriptor=fd)
                        okay,content=plugin_registry.interpret(result)
                    else:
                        result=tool_sandbox.run(call['arguments']['code'],seconds=5,cancelled=lambda:_cancelled(context),lease_descriptor=fd)
                        okay=result['status']=='completed' and result['exit_code']==0 and result['container_removed']
                        content=json.dumps({k:result.get(k) for k in ('status','stdout','stderr','exit_code')},allow_nan=False)
                    # Results retain the execution report even when too large for this model's context.
                    with transaction.atomic():
                        record,job=live(context,retain_terminal_report=True);messages=[*messages,{'role':'tool','tool_call_id':identifier,'name':call['name'],'content':content}]
                        _save(record,{'kind':'tool_result','id':identifier,'name':call['name'],'binding':binding,'result':result,'successful':bool(okay)},pending_call=None,messages=messages)
                    if not okay:raise ValueError('The actual tool returned a failure; inspect the retained structured result.')
    except Exception:
        # Private transport/model diagnostics never enter job logs. Preserve already committed evidence.
        try:
            with transaction.atomic():
                record,job=live(context,retain_terminal_report=True);_save(record,{'kind':'failure','reason':'The bounded tool run could not complete; inspect validation, tool reports and current permissions.'})
        except (ValueError,KeyError,TypeError):pass


def validate_trace(record):
    config=record.configuration;frozen=config['frozen'];trace=config['trace'];started={};results={};answers=[];models={};approvals={}
    ask=frozen.get('approval','auto')=='ask'
    if not config.get('complete') or config.get('pending_call') or config.get('awaiting_approval') or not isinstance(trace,list) or len(trace)>32:raise ValueError('Tool chat has no complete committed trace.')
    if type(config.get('model_turns')) is not int or not 1<=config['model_turns']<=3:raise ValueError('Invalid model turn count.')
    for event in trace:
        kind=event.get('kind')
        if kind=='model':
            value=event['input'];raw=runtime.native_input(value['messages'],value['tools'],value['max_tokens'])
            if value['tools']!=frozen['catalog']['tools'] or value['max_tokens']!=frozen['max_tokens']:raise ValueError('Trace tools differ from admission.')
            runtime.validate_report(event['report'],raw,value['max_tokens'])
            if type(event['turn']) is not int or not 0<=event['turn']<config['model_turns'] or event['turn'] in models:raise ValueError('Duplicate or invalid generation turn.')
            models[event['turn']]=event['report']
        elif kind=='tool_started':
            if event['id'] in started:raise ValueError('Duplicate tool dispatch.')
            import re
            match=re.fullmatch(r'call_([0-2])_([01])',event['id'])
            if match is None:raise ValueError('Tool call has no native generation identity.')
            turn,index=map(int,match.groups());model=models.get(turn,{})
            native=tool_schema.parse_reply(model.get('content',''),frozen['catalog']['tools'])
            if model.get('finish_reason')!='stop' or index>=len(native['calls']) or native['calls'][index]!=event['call']:
                raise ValueError('Tool dispatch differs from the actual validated model call.')
            tool_schema.arguments(event['call']['name'],event['call']['arguments'],frozen['catalog']['tools']);started[event['id']]=event
            if ask and approvals.get(event['id']) not in ('approve','always'):raise ValueError('Tool dispatch has no recorded approval.')
        elif kind=='approval':
            if not ask or event['id'] in approvals or event.get('decision') not in (*APPROVAL_DECISIONS,'timeout'):raise ValueError('Invalid tool approval event.')
            approvals[event['id']]=event['decision']
        elif kind=='tool_denied':
            if not ask or approvals.get(event['id']) not in ('deny','timeout') or event['id'] in started:raise ValueError('Denied tool has no recorded denial.')
        elif kind=='tool_result':
            if event['id'] not in started or event['id'] in results or event['successful'] is not True:raise ValueError('Tool result has no successful unique committed call.')
            name=started[event['id']]['call']['name']
            if event['name']!=name or event['binding']!=frozen['catalog']['bindings'][name]:raise ValueError('Tool result binding changed.')
            result=event['result']
            if event['binding']['kind'] in ('python','plugin'):
                if result.get('status')!='completed' or result.get('exit_code')!=0 or result.get('container_removed') is not True or result.get('isolation',{}).get('network')!='none':raise ValueError('Sandbox evidence is incomplete.')
            elif result.get('status')!='completed' or result.get('result',{}).get('is_error') is not False or result.get('protocol',{}).get('protocol_version') not in mcp.CONNECTED_PROTOCOLS:
                raise ValueError('MCP execution evidence is incomplete.')
            results[event['id']]=event
        elif kind=='answer':
            report=models.get(event['turn'],{});parsed=tool_schema.parse_reply(report.get('content',''),frozen['catalog']['tools'])
            if report.get('finish_reason')!='stop' or parsed['calls'] or parsed['content']!=event['content']:raise ValueError('Final answer has no actual complete model continuation.')
            answers.append(event['content'])
    if set(results)!=set(started) or len(started)>2 or len(models)>3 or answers!=[config.get('answer')]:raise ValueError('Tool trace is missing committed calls or its final answer.')
    return {'schema_version':'modelanvil.tool-chat-trace.v1','input_digest':record.input_digest,'source':runtime.SOURCE,
        'answer':answers[0],'trace':trace,'model_turns':config['model_turns'],'tool_calls':len(results),'production_qualified':False}


def finalize_job(job,status):
    if status in ('queued','interrupted'):return status
    record=owning_request(job,lock=True)
    if job.desired_action=='cancel':status='cancelled'
    if status=='succeeded':
        try:current_inputs(record,job);result=validate_trace(record)
        except (ValueError,KeyError,TypeError,OSError):status='failed'
        else:record.output_digest=digest(result)
    config=record.configuration;trace=config.get('trace',[])
    report={'schema_version':'modelanvil.tool-chat-trace.v1','status':status,'input_digest':record.input_digest,'source':runtime.SOURCE,
        'answer':config.get('answer','') if status=='succeeded' else '', 'trace':trace,'production_qualified':False}
    ref=_store(io.BytesIO(json.dumps(report,allow_nan=False).encode()),tenant=record.tenant_id,project=record.project_id,
        name='tool-trace.json',media_type='application/json',metadata={'kind':'tool_execution_trace','request_id':str(record.request_id)})
    record.configuration={**config,'trace_artifact':ref};record.status='completed' if status=='succeeded' else status;record.completed_at=timezone.now()
    record.usage={'completion_tokens':sum(c['tokens'] for c in config['charges'].values()),'model_turns':config['model_turns'],
        'tool_calls':config['tool_calls'],'unknown_inflight_tokens':sum(c['tokens'] for c in config['charges'].values() if c['basis']=='unknown_inflight_upper_bound')}
    record.elapsed_seconds=sum(e['report']['wall_seconds'] for e in trace if e.get('kind')=='model');record.save()
    reservation=BudgetReservation.all_objects.select_for_update().get(tenant_id=job.tenant_id,job_id=job.job_id)
    if reservation.state=='reserved':
        for identity,charge in config['charges'].items():
            UsageEvent.record(tenant_id=job.tenant_id,provider_event_key=f'tools:{identity}',quantity=charge['tokens'],unit=UNIT,reservation=reservation,
                detail={'request_id':str(record.request_id),**charge})
        reservation.settle(record.usage['completion_tokens'])
    return status


@transaction.atomic
def cancel(record):
    job=Job.all_objects.select_for_update().get(tenant_id=record.tenant_id,job_id=record.configuration['job_id'])
    if job.status in ('succeeded','failed','cancelled'):raise ValueError('This tool chat is already terminal.')
    job.desired_action='cancel'
    if job.status in ('queued','interrupted'):job.status=finalize_job(job,'cancelled')
    job.save(update_fields=['desired_action','status','updated_at']);return job
