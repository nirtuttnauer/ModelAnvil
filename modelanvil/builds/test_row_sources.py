"""Who wrote each training row: from the build that saves them to the published dataset version."""
import json

from django.test import SimpleTestCase, override_settings

from modelanvil.agent_access import tools
from modelanvil.artifacts.models import DatasetRevision
from modelanvil.builds import pipeline, teachers
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.test_teacher_choice import ChoiceFixture
from modelanvil.data import row_sources
from modelanvil.data.publication import prepare_source
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion

ZERO = dict.fromkeys(row_sources.KINDS, 0)


def record(text, **more):
    return {'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': 'billing'}], **more}


def jsonl(*records):
    return ''.join(json.dumps(item) + '\n' for item in records)


class MarkTests(SimpleTestCase):
    def prepared(self, *records, source_format='training'):
        return prepare_source(jsonl(*records).encode(), source_format=source_format)[0]

    def test_a_build_is_believed_and_covers_every_kind_of_row(self):
        with row_sources.declared({'id': 'far/x', 'name': 'X'}):
            prepared = self.prepared(record('one', written_by='teacher'), record('two', written_by='teacher'), record('three', written_by='person'),
                                     record('four', written_by='corrected'), record('five'), record('six', written_by='Dana'))
            found = row_sources.published(prepared)
        self.assertEqual(found['rows'], {**ZERO, 'teacher': 2, 'person': 1, 'corrected': 1, 'uploaded': 2})
        self.assertEqual(found['teachers'], [{'id': 'far/x', 'name': 'X', 'rows': 2, 'corrected': 0}])
        self.assertEqual(sum(found['rows'].values()), prepared['row_count'])

    def test_a_file_cannot_say_who_wrote_it(self):
        prepared = self.prepared(record('one', written_by='person'), record('two', written_by='teacher'))
        self.assertEqual(row_sources.published(prepared), {'version': 1, 'rows': {**ZERO, 'uploaded': 2}, 'teachers': []})
        with row_sources.declared({'id': 'far/x'}):
            envelopes = self.prepared(record('one', written_by='person'))['rows']
        prepared = self.prepared(*envelopes, source_format='jsonl')
        self.assertNotIn(row_sources.MARK, prepared['rows'][0]['metadata'])
        self.assertEqual(row_sources.published(prepared)['rows']['uploaded'], 1)

    def test_a_corrected_row_still_names_its_teacher(self):
        with row_sources.declared({'id': 'far/x'}):
            prepared = self.prepared(record('one', written_by='teacher'), record('two', written_by='teacher'))
        row_sources.corrected(prepared['rows'][0])
        found = row_sources.summary(prepared['rows'], [{'id': 'far/x'}])
        self.assertEqual((found['rows']['teacher'], found['rows']['corrected']), (1, 1))
        self.assertEqual(found['teachers'], [{'id': 'far/x', 'rows': 1, 'corrected': 1}])
        # Correcting every row, twice even, does not take the teacher and its terms off the record.
        for row in [*prepared['rows'], *prepared['rows']]:
            row_sources.corrected(row)
        found = row_sources.summary(prepared['rows'], [{'id': 'far/x', 'terms': {'license': 'MIT'}}])
        self.assertEqual((found['rows'], found['teachers']), ({**ZERO, 'corrected': 2}, [{'id': 'far/x', 'terms': {'license': 'MIT'}, 'rows': 0, 'corrected': 2}]))

    def test_correcting_an_uploaded_row_names_no_teacher(self):
        prepared = self.prepared(record('one'), record('two'))
        row_sources.corrected(prepared['rows'][0])
        found = row_sources.summary(prepared['rows'])
        self.assertEqual((found['rows'], found['teachers']), ({**ZERO, 'corrected': 1, 'uploaded': 1}, []))


@override_settings(ALLOWED_HOSTS=['testserver'])
class PublishedRowTests(ChoiceFixture):
    """The Train step of a real build saves its rows through the same API a person would use."""

    def publish(self, teacher, **fields):
        build, _ = self.start(teacher)
        examples = [{'input': f'Message number {i}', 'answer': 'billing', 'target': 'billing', 'status': 'verified', 'split': 'train'} for i in range(20)]
        dropped = [{**examples[0], 'input': 'Left out', 'split': 'dropped'}, {**examples[0], 'input': 'In the test', 'split': 'test'}]
        ModelBuild.all_objects.filter(pk=build.pk).update(step='train', status='running', examples=[*examples, *dropped], **fields)
        self.advance(build)
        self.assertEqual(build.error, '')
        return build, DatasetRevision.all_objects.get(pk=build.dataset_revision)

    def local(self, **metadata):
        tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.pk, name='tok', vocabulary_size=128)
        model = Model.objects.create(tenant_id=self.tenant.pk, project=self.project, name='Near-1B')
        return ModelVersion.objects.create(tenant_id=self.tenant.pk, project=self.project, model=model, revision_no=1, tokenizer=tokenizer,
                                           architecture_ref='llama', metadata=metadata)

    def test_an_outside_teacher_is_named_and_the_counts_are_the_builds(self):
        build, revision = self.publish(self.target)
        found = revision.metadata['row_sources']
        written = sum(e['split'] == 'train' for e in build.examples)
        self.assertEqual((found['rows'], revision.row_count), ({**ZERO, 'teacher': written}, written))
        [teacher] = found['teachers']
        self.assertEqual((teacher['name'], teacher['provider'], teacher['model'], teacher['rows']), ('Far Model', 'api.provider.example', 'far-1', written))
        self.assertEqual((teacher['terms']['reviewed'], teacher['terms']['limits_training'], teacher['terms']['link']), (False, 'unknown', ''))
        self.assertNotIn('not-a-real-key', str(revision.metadata))

    def test_a_local_teacher_carries_the_license_it_was_added_with(self):
        version = self.local(license_expression='apache-2.0', source={'repo_id': 'Example/Near-1B', 'revision': 'abc'})
        _, revision = self.publish('this_computer', teacher_model=str(version.model_version_id))
        [teacher] = revision.metadata['row_sources']['teachers']
        self.assertEqual((teacher['where'], teacher['model']), ('this_computer', 'Example/Near-1B@abc'))
        self.assertEqual((teacher['terms']['license'], teacher['terms']['limits_training'], teacher['terms']['checked_on']), ('Apache License 2.0', 'no', '2026-12-27'))

    def test_a_local_teacher_nobody_licensed_is_unknown_and_not_apache(self):
        version = self.local()
        self.assertEqual(version.license_evidence, 'apache-2.0')  # the field's default, which nobody declared
        build, _ = self.start('this_computer')
        build.teacher_model = str(version.model_version_id)
        terms = teachers.writer(build)['terms']
        self.assertEqual((terms['reviewed'], terms['license'], terms['limits_training'], terms['learns_from_prompts']), (False, '', 'unknown', 'no'))

    def test_mixing_keeps_the_marks_and_says_which_data_never_had_them(self):
        build, revision = self.publish(self.target)
        ctx = pipeline.context_for(build)
        file = jsonl(*(record(f'Uploaded {i}') for i in range(12)))
        uploaded = tools.upload_dataset(ctx, {'name': 'Mine', 'content': file, 'validation_percent': 10, 'test_percent': 0})['revision']['id']
        old = tools.upload_dataset(ctx, {'name': 'Old', 'content': jsonl(*(record(f'Older {i}') for i in range(12))),
                                         'validation_percent': 10, 'test_percent': 0})['revision']['id']
        before = DatasetRevision.all_objects.get(pk=old)
        metadata = {key: value for key, value in before.metadata.items() if key != 'row_sources'}
        DatasetRevision.all_objects.filter(pk=old).update(metadata=metadata)
        tools.mix_datasets(ctx, {'name': 'All', 'confirm': True, 'components': [
            {'dataset_revision': item, 'weight': 1} for item in (revision.pk, uploaded, old)]})
        made = DatasetRevision.all_objects.get(dataset__name='All')
        found = made.metadata['row_sources']
        self.assertEqual(sum(found['rows'].values()), made.row_count)
        self.assertTrue(all(found['rows'][kind] for kind in ('teacher', 'uploaded', 'not_recorded')), found)
        self.assertEqual((found['teachers'][0]['name'], found['teachers'][0]['rows']), ('Far Model', found['rows']['teacher']))

