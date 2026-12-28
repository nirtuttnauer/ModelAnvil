"""What a deployment's history says about rebuilt, imported and rolled back versions, and about older deployments."""
from datetime import timedelta
from unittest import mock

from django.utils import timezone

from modelanvil.builds.test_homes import HomesCase
from modelanvil.artifacts.models import Dataset, DatasetRevision
from modelanvil.ops import cleanup
from modelanvil.runners import model_memory
from modelanvil.runners.models import Model, ModelDeployment, ModelMemoryEntry, ModelVersion


class VersionHistoryTests(HomesCase):
    def version(self, label, rows):
        """A trained version, with the rows it learned from."""
        version, run = self.trained(label)
        dataset = Dataset.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name=f'{label} rows')
        run.dataset_revision = DatasetRevision.all_objects.create(tenant_id=self.tenant.pk, project=self.project, dataset=dataset,
                                                                  revision_no=1, manifest_digest=f'{rows:064d}', row_count=rows)
        run.save()
        return version, run

    def history(self, name='sorter'):
        response = self.client.get(f'/api/v1/deployments/{name}/memory/')
        self.assertEqual(response.status_code, 200, response.content)
        return response.json()

    def roll_back(self, name='sorter'):
        self.assertEqual(self.client.post(f'/api/v1/deployments/{name}/rollback/', format='json').status_code, 200)

    def before_the_record(self, version, when, name='sorter'):
        """A deployment from an older ModelAnvil: its own history is there, and nothing was recorded."""
        deployment = self.deploy(version, name)
        ModelMemoryEntry.all_objects.all().delete()
        deployment.history[0]['at'] = when.isoformat()
        ModelDeployment.all_objects.filter(pk=deployment.pk).update(history=deployment.history)

    def test_three_versions_and_one_rollback_give_four_entries(self):
        first = self.build()
        builds = [first, self.build(model=first.model), self.build(model=first.model)]
        made = [self.version(f'sorter {number}', rows) for number, rows in ((1, 100), (2, 130), (3, 160))]
        for build, (version, _) in zip(builds, made, strict=True):
            type(build).all_objects.filter(pk=build.pk).update(output_version=version)
            self.deploy(version, 'sorter')
        self.roll_back()

        state = self.history()
        ids = [str(version.model_version_id) for version, _ in made]
        self.assertEqual([(entry['how'], entry['sequence'], entry['model_version_id'], entry['previous_version_id']) for entry in state['entries']],
                         [('rollback', 2, ids[1], ids[2]), ('deploy', 3, ids[2], ids[1]), ('deploy', 2, ids[1], ids[0]), ('deploy', 1, ids[0], None)])
        self.assertEqual((state['live_sequence'], state['versions']), (2, 3))
        self.assertEqual([(entry['learned']['source'], entry['learned'].get('training_run_id'), entry['learned'].get('dataset'), entry['learned'].get('rows'))
                          for entry in reversed(state['entries'])],
                         [('training_run', str(run.run_id), f'sorter {number} rows r1', rows)
                          for number, (_, run), rows in zip((1, 2, 3), made, (100, 130, 160), strict=True)] + [('rollback', None, None, None)])

    def test_changing_only_the_settings_adds_no_entry(self):
        version, _ = self.trained('sorter')
        self.deploy(version, 'sorter')
        self.deploy(version, 'sorter', temperature=0.2)
        self.assertEqual([entry['how'] for entry in self.history()['entries']], ['deploy'])

    def test_an_imported_model_says_that_nothing_is_known_about_its_training(self):
        trained, _ = self.version('sorter', 50)
        self.deploy(trained, 'sorter')
        imported = ModelVersion.all_objects.create(
            tenant_id=self.tenant.pk, project=self.project, architecture_ref='llama', tokenizer=trained.tokenizer, revision_no=4,
            model=Model.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='from-a-file'))
        self.deploy(imported, 'sorter')
        latest = self.history()['entries'][0]
        self.assertEqual((latest['model_name'], latest['revision_no'], latest['sequence'], latest['learned']), ('from-a-file', 4, 2, {'source': 'none'}))

    def test_a_deployment_from_before_the_record_shows_where_it_starts(self):
        old, run = self.version('sorter', 50)
        when = timezone.now() - timedelta(days=90)
        self.before_the_record(old, when)

        state = self.history()
        self.assertEqual(ModelMemoryEntry.all_objects.count(), 0)  # opening the page writes nothing
        self.assertEqual((state['live_sequence'], state['versions']), (1, 1))
        start = state['entries'][0]
        self.assertEqual((start['how'], start['model_version_id'], start['at'], start['actor']), ('start', str(old.model_version_id), when.isoformat(), 'Nir'))
        self.assertEqual(start['learned']['training_run_id'], str(run.run_id))

        new, _ = self.version('sorter 2', 80)
        self.deploy(new, 'sorter')
        self.roll_back()
        state = self.history()
        self.assertEqual([(entry['how'], entry['sequence']) for entry in state['entries']], [('rollback', 1), ('deploy', 2), ('start', 1)])
        self.assertEqual(state['entries'][-1]['at'], when.isoformat())

    def test_an_old_deployment_whose_earlier_version_is_gone_still_answers(self):
        old, _ = self.trained('sorter')
        self.before_the_record(old, timezone.now())
        deployment = ModelDeployment.all_objects.get(name='sorter')
        with mock.patch.object(model_memory, '_start', return_value=None):
            self.assertEqual(self.history()['entries'], [])
            new, _ = self.trained('sorter 2')
            model_memory.remember(deployment, version=new, previous_uuid=old.model_version_id, how='deploy', actor='Nir')
        self.assertEqual([entry['how'] for entry in self.history()['entries']], ['deploy'])

    def test_the_schedule_removes_old_text_and_keeps_the_counts(self):
        version, _ = self.trained('sorter')
        self.deploy(version, 'sorter')
        ModelMemoryEntry.all_objects.update(learned={'source': 'self_improvement', 'fix_count': 3, 'reasons': {'wrong': 3},
                                                     'fixes': [{'reason': 'wrong', 'question': 'my-private-question', 'bad': 'b', 'fixed': 'c'}]})
        now = timezone.now()
        for days, kept in ((29, 1), (31, 0)):
            with mock.patch('django.utils.timezone.now', return_value=now + timedelta(days=days)):
                cleanup.run_due()
            learned = ModelMemoryEntry.all_objects.get().learned
            self.assertEqual((len(learned['fixes']), learned['fix_count'], learned['reasons']), (kept, 3, {'wrong': 3}))
