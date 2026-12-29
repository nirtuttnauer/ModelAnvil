"""The optional limit for unused builds: off by default, a week's notice on screen first, never a model in use."""
from datetime import timedelta
from unittest import mock

from django.test import tag
from django.utils import timezone

from modelanvil.builds import unused
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.test_removal import RemovalCase
from modelanvil.core.models import AuditEvent, CleanupRun, Deletion, ProjectPrivacyPolicy
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import Project, Role
from modelanvil.ops import cleanup
from modelanvil.runners.models import InferenceRequest, ModelDeployment, TrainingRun

DAY = timedelta(days=1)
URL = '/api/v1/privacy/coming-removals/'


@tag('postgresql')
class UnusedBuildTests(RemovalCase):
    def setUp(self):
        super().setUp()
        self.now = timezone.now()
        clock = mock.patch('django.utils.timezone.now', side_effect=lambda: self.now)
        clock.start(); self.addCleanup(clock.stop)
        self.admin = self.client_as(Role.ADMIN)

    def limit(self, days, project=None):
        project = project or self.project
        ProjectPrivacyPolicy.all_objects.get_or_create(tenant_id=project.tenant_id, project=project)
        unused.set_limit(project, days)

    def coming(self, client=None):
        response = (client or self.admin).get(URL)
        self.assertEqual(response.status_code, 200, response.content)
        reset_context()
        return response.json()['builds']

    def show(self):
        found = self.coming()
        self.assertEqual(self.admin.post(URL, {'shown': [item['build_id'] for item in found]}, format='json').status_code, 200)
        reset_context()
        return [item['name'] for item in found]

    def clean(self):
        CleanupRun.all_objects.update(next_at=self.now)
        cleanup.run_due()

    def left(self):
        return sorted(ModelBuild.all_objects.values_list('name', flat=True))

    def test_nothing_goes_without_a_limit(self):
        self.made('old')
        self.now += 2000 * DAY
        self.assertEqual(self.show(), [])
        self.clean()
        self.assertEqual(self.left(), ['old'])

    def test_a_build_goes_seven_days_after_the_notice_was_on_screen_and_never_before(self):
        build = self.made('old')
        stored = self.files()
        self.limit(30)
        self.now += 22 * DAY
        self.assertEqual(self.show(), [], 'it is not due within a week yet')
        self.now += 100 * DAY  # nobody opened the app
        self.clean()
        self.assertEqual(self.left(), ['old'], 'nobody was told')
        shown_at = self.now
        self.assertEqual(self.show(), ['old'])
        self.now = shown_at + 3 * DAY
        self.show()  # looking again does not start the week again
        self.now = shown_at + 7 * DAY - timedelta(minutes=1)
        self.clean()
        self.assertEqual(self.left(), ['old'])
        self.now = shown_at + 7 * DAY
        self.clean()
        self.assertEqual(self.left(), [])
        self.assertLess(len(self.files()), len(stored))
        self.assertEqual(Deletion.all_objects.get().state, 'done')
        event = AuditEvent.all_objects.get(action='model_build.delete')
        self.assertEqual((str(event.resource_id), event.input_snapshot, event.actor_type), (str(build.build_id), {'unused_build_days': 30}, 'system'))
        self.assertIn('limit', event.system_reason)

    def test_the_date_in_the_notice_is_the_date_it_goes(self):
        self.made('old')
        start = self.now
        self.limit(30)
        self.now = start + 25 * DAY
        self.show()
        date = unused.coming(self.project.pk)[0]['removed_after']
        self.assertEqual(date, self.now + 7 * DAY)
        self.now = date - timedelta(seconds=1)
        self.clean()
        self.assertEqual(self.left(), ['old'])
        self.now = date + timedelta(seconds=1)
        self.clean()
        self.assertEqual(self.left(), [])

    def test_a_model_in_use_never_goes(self):
        live, past, answers, working, kept = (self.made(name) for name in ('live', 'past', 'answers', 'working', 'kept'))
        self.deploy(live.output_version, 'app')
        self.deploy(past.output_version, 'other')
        self.deploy(self.base, 'other')  # the deployment can still go back to "past"
        ModelBuild.all_objects.filter(pk=working.pk).update(status='running')
        self.limit(30)
        self.now += 40 * DAY
        asked = InferenceRequest.all_objects.create(tenant_id=self.tenant.pk, project=self.project, model_version=answers.output_version, principal_id='x',
                                                    input_digest='d', configuration={}, status='succeeded')
        InferenceRequest.all_objects.filter(pk=asked.pk).update(created_at=self.now)
        self.assertEqual(self.show(), ['kept'])
        self.assertEqual(self.admin.post(URL, {'keep': str(kept.build_id)}, format='json').json()['builds'], [])
        reset_context()
        self.now += 8 * DAY
        self.clean()
        self.assertEqual(self.left(), ['answers', 'kept', 'live', 'past', 'working'])
        self.assertEqual(ModelDeployment.all_objects.count(), 2)

    def test_use_after_the_notice_starts_over(self):
        build = self.made('old')
        self.limit(30)
        self.now += 40 * DAY
        self.show()
        self.now += 6 * DAY
        self.deploy(build.output_version, 'app')
        self.now += 2 * DAY
        self.clean()
        self.assertEqual(self.left(), ['old'], 'it went live after the notice')
        ModelDeployment.all_objects.all().delete()
        ModelBuild.all_objects.filter(pk=build.pk).update(updated_at=self.now)
        self.clean()
        self.assertEqual(self.left(), ['old'], 'and was used today')
        self.now += 31 * DAY
        self.clean()
        self.assertEqual(self.left(), ['old'], 'the earlier notice does not count any more')

    def test_what_something_else_needs_stays_whole(self):
        build = self.made('old')
        other = self.training(self.dataset('later'))
        TrainingRun.all_objects.filter(pk=other.pk).update(base_model_version=build.output_version)
        self.limit(30)
        self.now += 60 * DAY
        self.assertEqual(self.show(), [], 'another model learned on from it')

    def test_another_limit_announces_again_and_switching_it_off_stops_it(self):
        self.made('old')
        self.limit(30)
        self.now += 60 * DAY
        self.show()
        self.limit(40)
        self.now += 10 * DAY
        self.clean()
        self.assertEqual(self.left(), ['old'])
        self.show()
        self.limit(None)
        self.now += 10 * DAY
        self.clean()
        self.assertEqual((self.left(), self.coming()), (['old'], []))

    def test_only_an_administrator_gives_and_answers_the_notice_and_only_for_this_project(self):
        self.made('mine')
        other = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.project.team, name='Other', slug='other')
        theirs = self.build('theirs', project=other)
        self.limit(30)
        self.limit(30, other)
        self.now += 60 * DAY
        viewer = self.client_as(Role.VIEWER)
        self.assertEqual([item['name'] for item in self.coming(viewer)], ['mine'])
        for role in (Role.VIEWER, Role.ENGINEER):
            self.assertEqual(self.client_as(role).post(URL, {'shown': [str(theirs.build_id)]}, format='json').status_code, 403)
            reset_context()
        self.assertEqual(self.admin.post(URL, {'keep': str(theirs.build_id)}, format='json').status_code, 400)
        self.assertEqual(self.admin.post(URL, {'shown': [str(theirs.build_id)]}, format='json').status_code, 200)
        self.assertEqual(self.admin.post(URL, {'shown': [], 'keep': 'x'}, format='json').status_code, 400)
        reset_context()
        self.assertIsNone(ModelBuild.all_objects.get(pk=theirs.pk).removal_shown_at)
