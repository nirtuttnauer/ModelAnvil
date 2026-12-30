from __future__ import annotations

import hashlib
import itertools

from modelanvil.builds import asking, fixed_tests, homes, needs, own_data, progress, sent, source_rows, teacher, teachers
from modelanvil.builds.progress import Paused, StepError
from modelanvil.builds.steps.base import Step
from modelanvil.data import row_sources
from modelanvil.data.copies import Copies


def keep_test_apart(build):
    """Take training examples that repeat a blind case out of training: people may have corrected or added cases since
    they were written, and a fixed test of an earlier build may score this model again. Returns how many were taken out."""
    cases, count = fixed_tests.kept_apart(build), 0
    known = Copies([*cases, *(example['input'] for example in build.examples)])
    for example in build.examples:
        if example.get('split') == 'train' and any(known.repeats(example['input'], case) for case in cases):
            example['split'], count = 'dropped', count + 1
    return count


def training_data(build, ctx, kind, content):
    """``(revision id, rows)`` of the dataset this build trains on, uploaded once.

    Dataset names are unique in a workspace. The name carries the build's id, so building the same thing twice works, and
    a build that was stopped between the upload and saving its result finds its dataset instead of tripping over the name."""
    from modelanvil.agent_access import tools
    from modelanvil.artifacts.models import Dataset, DatasetRevision
    digest = hashlib.sha256(content.encode()).hexdigest()[:8]
    ending = f' ({kind}, build {build.build_id.hex[-8:]}-{digest})'
    names = (f'{build.name}{ending}' + (f' {number}' if number > 1 else '') for number in itertools.count(1))
    for name in names:
        dataset = Dataset.all_objects.filter(tenant_id=build.tenant_id, name=name).first()
        if dataset is None:
            uploaded = tools.upload_dataset(ctx, {'name': name, 'content': content, 'validation_percent': 10, 'test_percent': 0})
            return uploaded['revision']['id'], uploaded['revision'].get('row_count')
        ready = dataset.revisions.filter(state=DatasetRevision.State.PUBLISHED, project_id=build.project_id).first()
        if ready:
            return ready.pk, ready.row_count
        # Stopped before the data was prepared: leave that empty dataset and use the next name.


class Train(Step):
    """Upload the training rows, start a training run and follow it. The run itself is a job in another process."""
    id = 'train'
    title = 'Train'

    def run(self, build, ctx):
        from modelanvil.agent_access import tools
        from modelanvil.agent_access.tools import ToolError
        try:
            if not build.dataset_revision:
                removed = keep_test_apart(build)
                train = [e for e in build.examples if e.get('split') == 'train']
                content = teacher.training_jsonl(train)
                if build.source:
                    rows, repeated = source_rows.for_training(build)
                    removed += len(repeated)
                    if repeated:
                        split = build.result['split']
                        build.result = {**build.result, 'split': {**split, 'train': len(rows), 'dropped': {**split['dropped'], 'repeats_test': split['dropped'].get('repeats_test', 0) + len(repeated)}}}
                    build.result = {**build.result, 'split': {**build.result['split'], 'teacher': len(train)}}
                    train, content = [*rows, *train], own_data.training_records(rows, train, bool((build.source_revision.metadata or {}).get('row_sources')))
                trained_on = build.source_revision
                if 'rows' in build.result:
                    from modelanvil.artifacts.models import DatasetRevision
                    from modelanvil.builds import next_version
                    trained_on = DatasetRevision.all_objects.filter(pk=build.previous.dataset_revision, tenant_id=build.tenant_id).first() if build.previous_id else None
                    rows, repeated = next_version.training_rows(build)
                    removed += repeated
                    content = own_data.training_records(rows, train, bool(((trained_on.metadata if trained_on else None) or {}).get('row_sources')))
                    build.result = {**build.result, 'split': {**build.result['split'], 'train': len(rows), 'teacher': len(train)}}
                    train = [*rows, *train]
                if removed:
                    build.result = {**build.result, 'kept_out_of_training': removed}
                if len(train) < 8:
                    raise StepError(f'Only {len(train)} training examples are left after taking out {removed} that repeat a blind test case; at least 8 are needed.')
                earlier = ((trained_on.metadata or {}).get('row_sources') or {}).get('teachers', []) if trained_on else []
                with row_sources.declared(teachers.writer(build), *earlier):
                    build.dataset_revision, count = training_data(build, ctx, 'training rows' if build.source or 'rows' in build.result else 'teacher examples', content)
                if trained_on:
                    source_rows.link_source(build, trained_on)
                progress.mark(build, 'train', 'running', f'{count} examples are ready.'
                      + (f' {removed} that repeated a blind test case were left out.' if removed else ''))
                return
            if not build.training_run:
                needs.wait_for_disk(build, 'train')
                started = tools.start_fine_tune(ctx, {'dataset_revision': build.dataset_revision})
                build.training_run = str(started['run']['run_id'])
                progress.mark(build, 'train', 'running', f'Training queued: {started["steps"]} steps.')
                return
            run = tools.get_training_run(ctx, {'run_id': build.training_run})
        except ToolError as exc:
            if asking.is_busy(exc):
                raise Paused from None
            raise StepError(exc.message) from None
        status = run.get('status')
        build.in_line = status == 'queued'  # the computer is still training something else, so this is waiting
        if status == 'completed':
            trained, base = trained_models(build)
            sent.used_model(build, base)
            build.output_version = homes.trained_version(build.tenant_id, trained)
            build.result = {**build.result, 'trained_model': trained, 'base_model': base,
                            'training_loss': run.get('latest_loss'), 'training_steps': run.get('total_steps')}
            progress.move_on(build, 'train', note=f'Finished {run.get("total_steps")} steps.')
        elif status in ('failed', 'cancelled'):
            raise StepError(f'The training {status}. Open it for the reason.')
        else:
            progress.mark(build, 'train', 'running', f'Step {run.get("current_step") or 0} of {run.get("total_steps") or "?"}.')

    def works_elsewhere(self, build):
        return bool(build.training_run) and not getattr(build, 'in_line', False)

    def try_again(self, build):
        build.training_run = ''  # the failed run stays on Fine-tune; the dataset is used again

    def cancel(self, build):
        stop_training(build)


def stop_training(build):
    """Cancel the build's training run, if one is still going. Left alone, its job would keep the computer busy and
    even carry on after a restart, for a model nobody will use."""
    from modelanvil.runners.models import TrainingRun
    from modelanvil.runners.training.registry import cancel_run
    if not build.training_run:
        return
    run = TrainingRun.all_objects.filter(tenant_id=build.tenant_id, run_id=build.training_run).first()
    if run is None or run.status in ('completed', 'failed', 'cancelled'):
        return
    try:
        cancel_run(run)
    except ValueError:
        pass  # its job ended a moment ago, so there is nothing left to stop


def trained_models(build):
    """(trained, base) model version ids of the build's finished training run."""
    from modelanvil.runners.models import TrainingRun
    record = (TrainingRun.all_objects.select_related('output_model_version', 'base_model_version')
              .filter(tenant_id=build.tenant_id, run_id=build.training_run).first())
    if record is None or record.output_model_version is None or record.base_model_version is None:
        raise StepError('Training finished without a model to score.')
    return str(record.output_model_version.model_version_id), str(record.base_model_version.model_version_id)
