"""Reply ratings are project-scoped, one row per conversation turn, and replaceable."""
from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context, set_active_tenant
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.models import ChatReplyRating

PATH = '/api/v1/chat-reply-ratings/'
CONVERSATION = 'c0000000-0000-4000-8000-000000000001'


class ChatReplyRatingTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        tenant = Tenant.objects.create(slug='ratings', name='Ratings')
        team = Team.objects.create(tenant_id=tenant.pk, slug='team', name='Team')
        self.one = Project.objects.create(tenant_id=tenant.pk, team=team, slug='one', name='One')
        two = Project.objects.create(tenant_id=tenant.pk, team=team, slug='two', name='Two')
        set_active_tenant(tenant.pk)
        self.client, self.other = self.client_for(tenant, self.one), self.client_for(tenant, two)
        set_active_tenant(None)

    def client_for(self, tenant, project):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=project, name=project.slug, role=Role.ENGINEER, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret, HTTP_X_PROJECT_ID=str(project.pk))
        return client

    def test_a_turn_keeps_one_rating_that_can_change(self):
        first = self.client.post(PATH, {'conversation_id': CONVERSATION, 'message_index': 3, 'rating': 'up', 'model_name': 'Qwen'}, format='json')
        self.assertEqual(first.status_code, 201, first.content)
        self.assertEqual(first.data['rating'], 'up')
        again = self.client.post(PATH, {'conversation_id': CONVERSATION, 'message_index': 3, 'rating': 'down'}, format='json')
        self.assertEqual(again.status_code, 200, again.content)
        self.assertEqual((again.data['rating'], again.data['rating_id']), ('down', first.data['rating_id']))
        self.assertEqual(ChatReplyRating.all_objects.count(), 1)

    def test_ratings_are_project_scoped_and_listed_by_conversation(self):
        self.client.post(PATH, {'conversation_id': CONVERSATION, 'message_index': 1, 'rating': 'up'}, format='json')
        self.client.post(PATH, {'conversation_id': 'other-conversation', 'message_index': 1, 'rating': 'down'}, format='json')
        mine = self.client.get(f'{PATH}?conversation_id={CONVERSATION}')
        self.assertEqual([row['message_index'] for row in mine.data], [1])
        self.assertEqual(mine.data[0]['rating'], 'up')
        self.assertEqual(self.other.get(PATH).data, [])

    def test_a_rating_can_be_removed_again(self):
        saved = self.client.post(PATH, {'conversation_id': CONVERSATION, 'message_index': 2, 'rating': 'up'}, format='json')
        self.assertEqual(self.other.delete(f"{PATH}{saved.data['rating_id']}/").status_code, 404)
        removed = self.client.delete(f"{PATH}{saved.data['rating_id']}/")
        self.assertEqual(removed.status_code, 204, removed.content)
        self.assertEqual(ChatReplyRating.all_objects.count(), 0)

    def test_summary_counts_each_conversation(self):
        for conversation, index, rating in ((CONVERSATION, 1, 'up'), (CONVERSATION, 2, 'up'), (CONVERSATION, 3, 'down'), ('other', 1, 'down')):
            self.client.post(PATH, {'conversation_id': conversation, 'message_index': index, 'rating': rating}, format='json')
        rows = self.client.get(PATH + 'summary/').data
        self.assertEqual(rows, [{'conversation_id': CONVERSATION, 'up': 2, 'down': 1, 'total': 3},
                                {'conversation_id': 'other', 'up': 0, 'down': 1, 'total': 1}])
        self.assertEqual(self.other.get(PATH + 'summary/').data, [])

    def test_only_known_turns_and_ratings_are_accepted(self):
        for body in ({'conversation_id': CONVERSATION, 'message_index': 1, 'rating': 'sideways'},
                     {'conversation_id': CONVERSATION, 'rating': 'up'},
                     {'message_index': 1, 'rating': 'up'}):
            response = self.client.post(PATH, body, format='json')
            self.assertEqual(response.status_code, 400, body)
        self.assertEqual(ChatReplyRating.all_objects.count(), 0)
