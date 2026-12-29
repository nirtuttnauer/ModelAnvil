"""Carry model builds through their steps for the Playwright suite, with stand-ins for the models and the trainer.

Reading, checking, splitting, saving, scoring and deploying are the real thing. Only what needs a GPU is replaced: the
"trained model" is a registered model without weights. It answers with the label of the training row most like the
message, so it knows nothing but the rows it was given, and it answers the same in a build and to an app's request.

``e2e_builds.py runserver ...`` runs the API instead. Reading a build moves its quick steps along in the API's own
process, which has no trainer, so there only the runner above moves builds.
"""
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'modelanvil.settings')


@lru_cache(maxsize=64)
def rows_of(revision_pk):
    from modelanvil.api.resource_inspection import prepared_manifest
    from modelanvil.artifacts.models import DatasetRevision
    from modelanvil.builds import own_data, source_rows
    revision = DatasetRevision.all_objects.get(pk=revision_pk)
    with source_rows.acting_for(revision):
        return [(row['input'], row['answer']) for row in own_data.rows_of(prepared_manifest(revision))]


def answer(revision_pk, messages):
    from modelanvil.data.copies import similarity
    return max(rows_of(revision_pk), key=lambda row: similarity(row[0], messages[-1]['content']))[1]


@contextmanager
def models_without_weights():
    """Let the API load and ask the models ``train`` below registers. Every other model works as always."""
    from modelanvil.runners import inference, local_execution
    load, generate = local_execution.load_reference_bundle, inference.generate

    def load_bundle(version, **options):
        if rows := version.metadata.get('e2e_rows'):
            return {'config.json': {'context_window': 1024, 'e2e_rows': rows}, 'tokenizer_config.json': {}}, None, None
        return load(version, **options)

    def reply(session, messages, **options):
        rows = (session.get('bundle') or {}).get('config.json', {}).get('e2e_rows')
        if not rows:
            yield from generate(session, messages, **options)
            return
        yield {'text': answer(rows, messages)}
        yield {'finish_reason': 'stop', 'elapsed_seconds': 0.01, 'usage': {'prompt_tokens': 8, 'completion_tokens': 1, 'total_tokens': 9}}

    # The API's modules take these by name when they are first imported, so this has to be in place before that.
    with patch.object(local_execution, 'load_reference_bundle', load_bundle), patch.object(inference, 'generate', reply):
        yield


def main():
    from django.db import close_old_connections
    from modelanvil.agent_access import tools
    from modelanvil.artifacts.models import DatasetRevision
    from modelanvil.builds import asking, pipeline
    from modelanvil.builds.steps import train as train_step
    from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion
    from modelanvil.runners.training import general_runtime

    trained_on, ask_teacher = {}, asking.chat_with

    def train(ctx, args):
        revision = DatasetRevision.all_objects.get(pk=args['dataset_revision'])
        ids = {'tenant_id': revision.tenant_id, 'project_id': revision.project_id}
        version = ModelVersion.all_objects.create(**ids, model=Model.all_objects.create(**ids, name=f'Trained stand-in {revision.pk}'), architecture_ref=general_runtime.RUNTIME_ID,
                                                  tokenizer=TokenizerVersion.all_objects.create(**ids, name=f'Stand-in {revision.pk}'), metadata={'e2e_rows': revision.pk})
        run = str(version.model_version_id)
        trained_on[run] = revision.pk
        return {'run': {'run_id': run}, 'steps': 30}

    def chat_with(ctx, model, **options):
        if model != 'base' and model not in trained_on:
            return ask_teacher(ctx, model, **options)  # the provider scripts/e2e_server.py stands in for
        return lambda messages, *args: answer(trained_on[model], messages) if model in trained_on else 'I am not sure.'

    with models_without_weights(), \
         patch.object(tools, 'start_fine_tune', side_effect=train), \
         patch.object(tools, 'get_training_run', return_value={'status': 'completed', 'total_steps': 30}), \
         patch.object(asking, 'gpu_for', return_value=None), \
         patch.object(asking, 'chat_with', side_effect=chat_with), \
         patch.object(train_step, 'trained_models', side_effect=lambda build: (build.training_run, 'base')):
        while True:
            pipeline.run_due()
            close_old_connections()
            time.sleep(0.5)


def computer_ready():
    """Say that this computer can train, for a person who uses the stand-ins in their own browser."""
    from django.utils import timezone
    from modelanvil.api.views import guided_training
    return patch.object(guided_training, 'host_status', side_effect=lambda: {
        'available': True, 'busy': False, 'device': 'practice', 'memory_bytes': 32 * 1024 ** 3, 'memory_observed_at': timezone.now(),
        'message': 'Training runs on this computer. No server commands or cloud account needed.'})


def serve():
    from django.core.management import execute_from_command_line
    import e2e_models
    from modelanvil.builds import pipeline
    with models_without_weights(), patch.object(pipeline, 'advance', return_value=None), e2e_models.answering():
        with computer_ready() if os.environ.get('E2E_COMPUTER_READY') else nullcontext():
            execute_from_command_line(sys.argv)


if __name__ == '__main__':
    import django
    django.setup()
    serve() if len(sys.argv) > 1 else main()
