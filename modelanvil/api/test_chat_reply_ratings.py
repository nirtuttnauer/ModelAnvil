"""Ratings of chat replies: saved with the conversation, tied to the text that was rated."""
from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.models import ChatConversation, ChatReplyRating

PATH = '/api/v1/chat-conversations/'
MESSAGES = [{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hello'},
            {'role': 'user', 'content': 'Bye'}, {'role': 'assistant', 'content': 'See you'}]


class ReplyRatingTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(slug='ratings', name='Ratings')
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='team', name='Team')
        self.one, self.two = (Project.objects.create(tenant_id=self.tenant.pk, team=team, slug=slug, name=slug) for slug in ('one', 'two'))
        self.client = self.client_for(self.one)
        self.conversation = ChatConversation.all_objects.create(tenant_id=self.tenant.pk, project=self.one, title='Hi', messages=MESSAGES)
        self.path = f'{PATH}{self.conversation.conversation_id}/'

    def client_for(self, project, role=Role.ENGINEER):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=project, name=f'{project.slug}-{role}', role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret, HTTP_X_PROJECT_ID=str(project.pk))
        return client

    def rate(self, index, rating, client=None):
        return (client or self.client).post(self.path + 'rate-reply/', {'message_index': index, 'rating': rating}, format='json')

    def test_a_reply_keeps_one_rating_that_can_change_or_be_taken_back(self):
        self.assertEqual(self.rate(1, 'up').data['reply_ratings'], [{'message_index': 1, 'rating': 'up'}])
        self.assertEqual(self.rate(1, 'down').data['reply_ratings'], [{'message_index': 1, 'rating': 'down'}])
        self.rate(3, 'up')
        listed = self.client.get(PATH).data
        rows = listed['results'] if isinstance(listed, dict) else listed
        self.assertEqual(rows[0]['reply_ratings'], [{'message_index': 1, 'rating': 'down'}, {'message_index': 3, 'rating': 'up'}])
        self.assertEqual(self.rate(1, None).data['reply_ratings'], [{'message_index': 3, 'rating': 'up'}])

    def test_another_version_of_a_reply_starts_unrated_and_the_first_keeps_its_rating(self):
        self.rate(1, 'up')
        ChatConversation.all_objects.filter(pk=self.conversation.pk).update(messages=[MESSAGES[0], {'role': 'assistant', 'content': 'Hey'}])
        self.assertEqual(self.client.get(self.path).data['reply_ratings'], [])
        ChatConversation.all_objects.filter(pk=self.conversation.pk).update(messages=MESSAGES)
        self.assertEqual(self.client.get(self.path).data['reply_ratings'], [{'message_index': 1, 'rating': 'up'}])

    def test_only_saved_replies_and_known_ratings_are_accepted(self):
        for index, rating in ((0, 'up'), (9, 'up'), (-1, 'up'), (1, 'sideways'), (None, 'up')):
            self.assertEqual(self.rate(index, rating).status_code, 400, (index, rating))
        self.assertEqual(ChatReplyRating.all_objects.count(), 0)

    def test_other_projects_and_viewers_cannot_rate(self):
        self.assertEqual(self.rate(1, 'up', self.client_for(self.two)).status_code, 404)
        self.assertEqual(self.rate(1, 'up', self.client_for(self.one, Role.VIEWER)).status_code, 403)
        self.assertEqual(ChatReplyRating.all_objects.count(), 0)

    def test_deleting_the_conversation_deletes_its_ratings(self):
        self.rate(1, 'up')
        self.assertEqual(self.client.delete(self.path).status_code, 204)
        self.assertEqual(ChatReplyRating.all_objects.count(), 0)
