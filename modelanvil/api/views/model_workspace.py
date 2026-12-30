"""Model discovery, immutable acquisition and local chat completion APIs."""
from contextlib import ExitStack
from contextvars import copy_context
import hashlib
import io
from itertools import chain
import json
from pathlib import Path
import time

from django.db import transaction
from django.http import StreamingHttpResponse
from django.utils import timezone
from rest_framework import serializers
from rest_framework.decorators import action
from rest_framework.renderers import JSONRenderer
from rest_framework.response import Response

from modelanvil.device_admission import DeviceBusy
from modelanvil.api.views._workspace.common import CompletionInput, _external_inference, selected_project
from modelanvil.api.views._workspace.comparisons import ComparisonInput, ComparisonSerializer, ComparisonViewSet
from modelanvil.api.views._workspace.conversations import (
    MAX_TEST_CASES,
    MAX_TEST_RUNS,
    MAX_TEST_SETS,
    OUTCOMES,
    ConversationSerializer,
    ConversationViewSet,
    PresetSerializer,
    PresetViewSet,
    TestRunInput,
    TestSetSerializer,
    TestSetViewSet,
    _clean_text,
)
from modelanvil.api.views._workspace.deployments import (
    DeploymentViewSet,
    _cycle_json,
    _deployment_json,
    _running_canaries,
    _self_improvement_json,
)
from modelanvil.api.views._workspace.examples import (
    MAX_CHAT_EXAMPLES,
    CapturedExchangeSerializer,
    CapturedExchangeViewSet,
    CaptureSettingsInput,
    ExampleSerializer,
    ExampleViewSet,
    KeepInput,
)
from modelanvil.api.views._workspace.imports import ImportInput, ImportSerializer, ModelImportViewSet
from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.builds import names
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.models import get_accessible_queryset
from modelanvil.runners.inference import generate, local_session, validate_messages
from modelanvil.runners.models import InferenceRequest, ModelDeployment, ModelVersion

__all__ = [
    'MAX_CHAT_EXAMPLES', 'MAX_TEST_CASES', 'MAX_TEST_RUNS', 'MAX_TEST_SETS', 'OUTCOMES',
    'CaptureSettingsInput', 'CapturedExchangeSerializer', 'CapturedExchangeViewSet',
    'ComparisonInput', 'ComparisonSerializer', 'ComparisonViewSet',
    'CompletionEventRenderer', 'CompletionInput', 'CompletionStream',
    'ConversationSerializer', 'ConversationViewSet', 'DeploymentViewSet',
    'ExampleSerializer', 'ExampleViewSet', 'ImportInput', 'ImportSerializer',
    'InferenceViewSet', 'KeepInput', 'ModelImportViewSet', 'PresetSerializer',
    'PresetViewSet', 'TestRunInput', 'TestSetSerializer', 'TestSetViewSet',
    '_clean_text', '_cycle_json', '_deployment_json', '_external_inference',
    '_running_canaries', '_self_improvement_json', 'generate', 'local_session',
    'selected_project', 'validate_messages',
]


# How often access is checked again while an answer that is not streamed is being written. It is always checked before the answer leaves.
RECHECK_SECONDS = 0.5


class CompletionStream:
    def __init__(self, iterator, stack, on_close):
        self.iterator, self.stack, self.on_close = iterator, stack, on_close
        self.closed = False
        self.context = copy_context()

    def __iter__(self):
        try:
            while True:
                try:
                    value = self.context.run(next, self.iterator)
                except StopIteration:
                    return
                yield value
        finally:
            self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.context.run(self.iterator.close)
            finally:
                try:
                    self.context.run(self.on_close)
                finally:
                    self.context.run(self.stack.close)


class CompletionEventRenderer(JSONRenderer):
    media_type = 'text/event-stream'
    format = 'sse'


def _build_completion_body(base, output, final, session, options, runtime_evidence):
    # Opt-in CPU fallback reports the device that actually ran, never the requested GPU.
    fallback = session.get('fallback')
    return {
        **base,
        'object': 'chat.completion',
        'choices': [{
            'index': 0,
            'message': {'role': 'assistant', 'content': output},
            'finish_reason': final['finish_reason'],
        }],
        'usage': final['usage'],
        'modelanvil': {
            'device': fallback['actual_device'] if fallback else options['device'],
            'elapsed_seconds': final['elapsed_seconds'],
            **({'requested_device': options['device'], 'fallback': fallback} if fallback else {}),
            **({'runtime': runtime_evidence} if runtime_evidence else {}),
        },
    }


def _sse_response(stream):
    response = StreamingHttpResponse(stream, content_type='text/event-stream')
    response['Cache-Control'] = 'no-cache'
    response['X-Accel-Buffering'] = 'no'
    return response


class InferenceViewSet(TenantScopedViewSet):
    queryset = ModelVersion.objects.select_related('model', 'tokenizer')
    serializer_class = None
    http_method_names = ['get', 'post', 'head', 'options']

    def get_renderers(self):
        if getattr(self, 'action', None) == 'completions':
            return [JSONRenderer(), CompletionEventRenderer()]
        return super().get_renderers()

    def create(self, request):
        from rest_framework.exceptions import MethodNotAllowed
        raise MethodNotAllowed('POST')

    def retrieve(self, request, pk=None):
        from rest_framework.exceptions import NotFound
        raise NotFound()

    @action(detail=False, methods=['post'], url_path='upload-image')
    def upload_image(self, request):
        from modelanvil.runners.model_catalog import _store
        from modelanvil.runners.training.vlm_math import PicturesUnavailable, decode_image
        project = selected_project()
        file = request.data.get('file')
        if file is None or not hasattr(file, 'read') or not 0 < file.size <= 2 * 1024**2:
            raise serializers.ValidationError('Choose one PNG/JPEG image of at most 2 MiB and 1024 by 1024 pixels.')
        raw = file.read(2 * 1024**2 + 1)
        media = 'image/png' if raw.startswith(b'\x89PNG\r\n\x1a\n') else 'image/jpeg'
        try:
            _, pin = decode_image(raw, media)
            ref = _store(
                io.BytesIO(raw), tenant=get_active_tenant(), project=project.pk,
                name='vision-image', size=len(raw), media_type=media,
                metadata={'kind': 'vision_image', **pin},
            )
        except PicturesUnavailable as exc:
            raise serializers.ValidationError(str(exc)) from None
        except (ValueError, OSError):
            raise serializers.ValidationError('Image is malformed or exceeds the supported PNG/JPEG limits.') from None
        return Response({**ref, 'image': pin}, status=201)

    @action(detail=False, methods=['post'], url_path='extract-document')
    def extract_document(self, request):
        """Return a document's text so chat can include it in a message. Nothing is stored."""
        from modelanvil.rag import attachments
        selected_project()
        if set(request.data) - {'file'}:
            raise serializers.ValidationError('Submit only one file.')
        file = request.data.get('file')
        if file is None or not hasattr(file, 'read') or not 0 < file.size <= 1024**2:
            raise serializers.ValidationError('Attach one PDF, DOCX or UTF-8 text file of at most 1 MiB.')
        try:
            text, metadata = attachments.extract(file.read(1024**2 + 1), file.name)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        return Response({
            'name': Path(file.name).name[:180], 'text': text, 'characters': len(text),
            'source_sha256': metadata['source_sha256'], 'extraction': metadata['extraction'],
        })

    def list(self, request):
        selected_project()
        from django.db.models import Q
        from modelanvil.runners.capabilities import model_capabilities
        from modelanvil.runners.inference import model_chat_template
        from modelanvil.runners.models import AlignmentRun, TrainingRun
        from modelanvil.runners.training import (
            cpu_hf_runtime,
            cpu_vlm_runtime,
            general_runtime,
            hf_runtime,
            mlx_runtime,
            runtime,
            vlm_runtime,
        )
        runtime_ids = [
            cpu_hf_runtime.RUNTIME_ID, hf_runtime.RUNTIME_ID, mlx_runtime.RUNTIME_ID,
            vlm_runtime.RUNTIME_ID, cpu_vlm_runtime.RUNTIME_ID, runtime.RUNTIME_ID, general_runtime.RUNTIME_ID,
        ]
        trained_runs = get_accessible_queryset(TrainingRun).filter(
            status='completed', job__status='succeeded', base_model_version__architecture_ref__in=runtime_ids,
        ).select_related('base_model_version').order_by('-created_at', '-pk')
        lineage = {}
        for run in trained_runs:
            if run.output_model_version_id:
                lineage.setdefault(run.output_model_version_id, run)
        aligned = get_accessible_queryset(AlignmentRun).filter(
            status='completed', job__status='succeeded',
        ).values('output_model_version_id')
        rows = self.get_queryset().filter(
            Q(metadata__imported=True)
            | Q(metadata__managed_local=True)
            | Q(pk__in=lineage)
            | Q(pk__in=aligned)
            | Q(architecture_ref__in=runtime_ids)
        ).exclude(architecture_ref__in=['modelanvil.ocr.v1', 'modelanvil.laya.v1'])
        rows = list(rows)
        names.fill(rows)
        eligible = [(v, model_capabilities(v)['chat']) for v in rows]
        eligible_ids = {str(v.model_version_id) for v, capability in eligible if capability['eligible']}
        aligned_ids = set(aligned.values_list('output_model_version_id', flat=True))
        entries = [
            {
                'id': str(v.model_version_id), 'object': 'model',
                'created': int(v.created_at.timestamp()), 'owned_by': 'modelanvil', 'name': v.model.name, **names.shown(v),
                'format': capability.get('format', v.metadata.get('format', 'safetensors')),
                'load_tested': bool(capability.get('load_tested_devices')),
                'load_tested_devices': capability.get('load_tested_devices', []),
                'devices': capability['devices'], 'max_tokens': capability['max_tokens'],
                'context_limit': capability['context_limit'],
                'tokenizer_kind': capability.get('tokenizer_kind'),
                'modalities': capability.get('modalities', ['text']),
                'training_run_id': str(lineage[v.pk].run_id) if v.pk in lineage else None,
                # Also true where the run itself is not listed: a build's model, an aligned one, or one whose base is gone.
                'made_here': bool(v.pk in lineage or v.pk in aligned_ids or names.built(v) or v.metadata.get('source_run_id')),
                'base_model_id': (
                    str(lineage[v.pk].base_model_version.model_version_id)
                    if v.pk in lineage and str(lineage[v.pk].base_model_version.model_version_id) in eligible_ids
                    else None
                ),
                'has_chat_template': bool(model_chat_template(v)),
                'chat_template': model_chat_template(v),
            }
            for v, capability in eligible if capability['eligible']
        ]
        # A trained model that fails its check is named with the reason; leaving it out would read as "you have none".
        unavailable = [{'id': str(v.model_version_id), 'name': v.model.name, **names.shown(v), 'reason': capability['reason']}
                       for v, capability in eligible
                       if not capability['eligible'] and (v.pk in lineage or v.pk in aligned_ids) and v.state not in ('archived', 'rejected')]
        # Deployment names come first: apps should call the stable name, not a version ID.
        by_id = {entry['id']: entry for entry in entries}
        named = [
            {
                **by_id[str(item.model_version.model_version_id)],
                'id': item.name, 'name': item.name,
                'deployment': {
                    'name': item.name,
                    'model_version_id': str(item.model_version.model_version_id),
                    'model_name': item.model_version.model.name,
                },
            }
            for item in ModelDeployment.all_objects.select_related('model_version__model').filter(
                tenant_id=get_active_tenant(), project=selected_project(),
            )
            if str(item.model_version.model_version_id) in by_id
        ]
        return Response({'object': 'list', 'data': named + entries + _external_inference().catalog(get_active_tenant(), get_active_project()),
                         'unavailable': unavailable})

    @action(detail=False, methods=['post'], url_path='chat/completions')
    def completions(self, request):
        project = selected_project()
        deployment, served, arm, canary = self._apply_deployment(request, project)
        request._request.modelanvil_deployment = deployment
        request._request.modelanvil_canary = (canary.canary_id, arm) if canary is not None else None
        response = self._completions(request, project)
        if deployment is not None:
            response['X-ModelAnvil-Deployment'] = (
                f'{deployment.name}; model={served.model_version_id}'
                + ('; canary=1' if arm == 'canary' else '')
            )
        return response

    def _apply_deployment(self, request, project):
        """A deployment name in ``model`` becomes its version, with the deployment's prompt and defaults."""
        from modelanvil.runners import canary, deployments
        data = request.data
        if not isinstance(data, dict):
            return None, None, None, None
        deployment = deployments.resolve(data.get('model'), tenant=get_active_tenant(), project=project)
        if deployment is None:
            return None, None, None, None
        served, arm, running = canary.route(deployment, data)
        request._full_data = deployments.apply(dict(data), deployment, version=served)
        return deployment, served, arm, running

    def _completions(self, request, project):
        if 'tools' in request.data or 'tool_choice' in request.data:
            from modelanvil.api.views.tools import compatible_completion
            return compatible_completion(self, request, project)
        from modelanvil.runners import openai_compat
        try:
            body, compatibility = openai_compat.normalize(request.data)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        response = self._completion(request, project, body)
        if compatibility:
            response['X-ModelAnvil-Compatibility'] = '; '.join(compatibility)
        return response

    def _resolve_target_and_guard(self, options, tenant, project):
        from modelanvil.runners.inference import snapshot_guard
        from modelanvil.runners.training.runtime import digest

        version = self.get_queryset().filter(model_version_id=options['model']).first()
        provider = None
        if version is None:
            try:
                provider = _external_inference().resolve(options['model'], tenant, project.pk)
            except ValueError:
                from rest_framework.exceptions import NotFound
                raise NotFound('Model or provider is unavailable in this project.') from None

        try:
            if provider is not None:
                def guard():
                    if _external_inference().resolve(options['model'], tenant, project.pk) != provider:
                        raise ValueError('External provider configuration changed.')
                guard()
                guard.identity = digest(provider)
            else:
                guard = snapshot_guard(version, tenant, project.pk)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

        image_id = options.get('image_artifact')
        if (guard.format == 'vision' if version is not None else False) != (image_id is not None):
            raise serializers.ValidationError('Vision chat requires one image artifact; other models accept text only.')
        if image_id is not None:
            guard = self._wrap_vision_guard(guard, image_id, tenant, project.pk)
            # JSON persistence uses string identities; never serialize raw image bytes.
            options['image_artifact'] = str(image_id)
        return version, provider, guard, image_id

    @staticmethod
    def _wrap_vision_guard(model_guard, image_id, tenant, project_pk):
        from modelanvil.runners.training.runtime import digest
        from modelanvil.runners.training.vlm_data import read_image
        try:
            _, image_pin = read_image(image_id, tenant, project_pk)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

        def guard():
            model_guard()
            if read_image(image_id, tenant, project_pk)[1] != image_pin:
                raise ValueError('Vision image inputs or current access changed.')

        guard.format = model_guard.format
        guard.identity = digest({'model': model_guard.identity, 'image': image_pin})
        return guard

    @staticmethod
    def _build_runtime_evidence(version, guard, device):
        if version is None:
            return {}
        from modelanvil.runners.inference import runtime_input_identity, runtime_provenance, runtime_signature
        return {
            'format': guard.format,
            'signature': runtime_signature(guard.format, device),
            'input_identity': runtime_input_identity(version),
            'device': device,
            'provenance': runtime_provenance(guard.format, device),
        }

    def _make_access_checker(self, request, tenant, project, guard):
        def assert_current():
            from modelanvil.identity.auth import ApiKeyAuthentication, TenantRBAC
            principal = ApiKeyAuthentication().authenticate(request)
            if (
                principal is None
                or principal[0].pk != request.user.pk
                or get_active_tenant() != tenant
                or get_active_project() != project.pk
                or not TenantRBAC().has_permission(request, self)
            ):
                raise ValueError('Current inference access is unavailable.')
            guard()
        return assert_current

    @staticmethod
    def _serve_replayed_completion(replay, options, assert_current, stack):
        from modelanvil.runners import inference_replay
        try:
            assert_current()
        except ValueError as exc:
            raise serializers.ValidationError('Current inference inputs changed; cached output withheld.') from exc
        body = replay.response_body
        if options['stream']:
            include_usage = options.get('stream_options', {}).get('include_usage', False)
            iterator = inference_replay.events(body, assert_current, include_usage=include_usage)
            response = _sse_response(CompletionStream(iterator, stack, lambda: None))
        else:
            response = Response(body)
        return inference_replay.headers(response, replay, True)

    @staticmethod
    def _persist_completion_finish(
        *, request, project, record, replay, version, provider, guard, image_id,
        options, base, output, final, session, runtime_evidence, status, busy=False,
    ):
        from modelanvil.ops.inference_telemetry import record_completion
        from modelanvil.runners import canary, failure_inbox, inference_replay, traffic_capture

        provider_evidence = (
            {'provider_snapshot': {**record.provider_snapshot, 'reported_model': final.get('provider_model')}}
            if provider is not None and status == 'completed'
            else {}
        )
        if status == 'completed' and provider is None:
            from modelanvil.runners.inference import runtime_observation, runtime_provenance, runtime_signature
            runtime_evidence['observation'] = runtime_observation(session)
            if session.get('fallback'):
                # A fallback receipt is CPU evidence; it cannot load-test the requested GPU device.
                actual = session['fallback']['actual_device']
                runtime_evidence.update(
                    device=actual, requested_device=options['device'],
                    signature=runtime_signature(guard.format, actual),
                    provenance=runtime_provenance(guard.format, actual),
                )
            record.configuration['_runtime'] = runtime_evidence

        with transaction.atomic():
            changed = InferenceRequest.all_objects.filter(pk=record.pk, status='running').update(
                status=status,
                completed_at=timezone.now(),
                usage=final.get('usage'),
                elapsed_seconds=final.get('elapsed_seconds'),
                output_digest=hashlib.sha256(output.encode()).hexdigest() if output else '',
                configuration=record.configuration,
                **provider_evidence,
            )
            if changed:
                body = _build_completion_body(base, output, final, session, options, runtime_evidence) if status == 'completed' else None
                inference_replay.finish(replay, body)

        if not changed:
            return
        record_completion(
            record, status, final, provider=provider is not None, busy=busy,
            device=(session.get('fallback') or {}).get('actual_device') or options.get('device'),
        )
        if status == 'completed' and image_id is None:
            traffic_capture.record(
                request, project, model_ref=str(options['model']),
                model_name=version.model.name if version is not None else record.provider_snapshot.get('name', ''),
                messages=options['messages'], reply=output,
                usage=final.get('usage'), elapsed_seconds=final.get('elapsed_seconds'),
            )
        if status == 'completed':
            failure_inbox.catch(
                request, project, record=record, messages=options['messages'],
                reply=output, finish_reason=final.get('finish_reason'),
            )
        canary.observe(request, record=record, status=status, reply=output, finish_reason=final.get('finish_reason'))

    def _completion(self, request, project, body):
        from modelanvil.runners import inference_replay
        from modelanvil.runners.training.runtime import digest

        form = CompletionInput(data=body)
        form.is_valid(raise_exception=True)
        options = form.validated_data
        if request.accepted_renderer.format == 'sse' and not options['stream']:
            raise serializers.ValidationError('Accept: text/event-stream requires stream: true.')

        tenant = get_active_tenant()
        version, provider, guard, image_id = self._resolve_target_and_guard(options, tenant, project)
        if provider is not None and 'device' not in body:
            # A provider runs elsewhere, so apps and agents that send no device mean the only one it has.
            options['device'] = 'external'
        stack = ExitStack()
        replay, replayed = inference_replay.reserve(request, options, guard.identity)
        tenant = get_active_tenant()
        assert_current = self._make_access_checker(request, tenant, project, guard)

        if replayed:
            return self._serve_replayed_completion(replay, options, assert_current, stack)

        runtime_evidence = self._build_runtime_evidence(version, guard, options['device'])
        record = InferenceRequest.all_objects.create(
            tenant_id=tenant, project=project, model_version=version,
            provider_snapshot=_external_inference().public_target(str(options['model']), provider) if provider else {},
            principal_id=str(request.user.pk), input_digest=digest(options['messages']),
            configuration={
                **{k: v for k, v in options.items() if k not in {'messages', 'model'}},
                **({'_runtime': runtime_evidence} if runtime_evidence else {}),
            },
        )
        output = ''
        measurement = {}
        session = {}
        base = {'id': 'chatcmpl-' + record.request_id.hex, 'created': int(time.time()), 'model': str(options['model'])}

        def record_finish(status, final=None, busy=False):
            self._persist_completion_finish(
                request=request, project=project, record=record, replay=replay,
                version=version, provider=provider, guard=guard, image_id=image_id,
                options=options, base=base, output=output, final=final or measurement,
                session=session, runtime_evidence=runtime_evidence, status=status, busy=busy,
            )

        try:
            if provider is not None:
                parts = stack.enter_context(_external_inference().session(
                    provider, options['messages'], max_tokens=options['max_tokens'],
                    temperature=options['temperature'], seed=options['seed'],
                    prompt_format=options['prompt_format'], device=options['device'],
                ))
            else:
                session = stack.enter_context(local_session(
                    version, tenant=tenant, project=project.pk, device=options['device'],
                    allow_cpu_fallback=True, keep_warm=True,
                    **({'image_id': image_id} if image_id is not None else {}),
                ))
                measurement = session.setdefault('measurement', {})
                parts = generate(
                    session, options['messages'], max_tokens=options['max_tokens'],
                    temperature=options['temperature'], seed=options['seed'], prompt_format=options['prompt_format'],
                )
            first = next(parts)
            assert_current()
        except Exception as exc:
            stack.close()
            record_finish('failed', busy=isinstance(exc, DeviceBusy))
            message = str(exc) if isinstance(exc, ValueError) else 'Model could not load or generate; check runtime compatibility and memory.'
            raise serializers.ValidationError(message) from exc

        def events():
            nonlocal output
            try:
                assert_current()
                yield 'data: ' + json.dumps({
                    **base, 'object': 'chat.completion.chunk',
                    'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}],
                }) + '\n\n'
                for part in chain([first], parts):
                    assert_current()
                    output += part.get('text', '')
                    done = part.get('finish_reason')
                    chunk = {
                        **base, 'object': 'chat.completion.chunk',
                        'choices': [{'index': 0, 'delta': {'content': part['text']} if 'text' in part else {}, 'finish_reason': done}],
                    }
                    if done:
                        record_finish('completed', part)
                        chunk['modelanvil'] = _build_completion_body(base, output, part, session, options, runtime_evidence)['modelanvil']
                    yield 'data: ' + json.dumps(chunk) + '\n\n'
                    if done and part['usage'] is not None and options.get('stream_options', {}).get('include_usage'):
                        assert_current()
                        yield 'data: ' + json.dumps({
                            **base, 'object': 'chat.completion.chunk', 'choices': [], 'usage': part['usage'],
                        }) + '\n\n'
            except Exception:
                record_finish('failed')
                yield 'data: ' + json.dumps({
                    'error': {'message': 'Generation failed; check the selected runtime, destination and access.', 'type': 'inference_error'},
                }) + '\n\n'
            finally:
                try:
                    parts.close()
                finally:
                    try:
                        record_finish('cancelled')
                    finally:
                        # Release admission before clients receive DONE.
                        stack.close()
            yield 'data: [DONE]\n\n'

        if options['stream']:
            def closed():
                try:
                    parts.close()
                finally:
                    record_finish('cancelled')
            return inference_replay.headers(_sse_response(CompletionStream(events(), stack, closed)), replay)

        try:
            text, final, checked = '', {}, time.monotonic()
            for part in chain([first], parts):
                # Nothing leaves before the whole answer is there. A check on the way only stops an answer nobody may read
                # any more, and one for every word can take longer than the words.
                if time.monotonic() - checked >= RECHECK_SECONDS:
                    assert_current()
                    checked = time.monotonic()
                text += part.get('text', '')
                if 'finish_reason' in part:
                    final = part
            assert_current()
            output = text
            record_finish('completed', final)
            body = _build_completion_body(base, output, final, session, options, runtime_evidence)
            return inference_replay.headers(Response(body), replay)
        except ValueError as exc:
            raise serializers.ValidationError('Model inputs or current access changed; output withheld.') from exc
        finally:
            parts.close()
            stack.close()
            record_finish('failed')
