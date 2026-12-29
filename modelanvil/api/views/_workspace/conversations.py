"""Chat conversations, presets, and conversation test sets."""
import hashlib
import math

from django.db import IntegrityError
from rest_framework import serializers
from rest_framework.decorators import action
from rest_framework.response import Response

from modelanvil.api.views._workspace.common import CompletionInput, _external_inference, selected_project
from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.models import get_accessible_queryset
from modelanvil.runners.inference import validate_messages
from modelanvil.runners.models import ChatConversation, ChatPreset, ChatReplyRating, ConversationTestSet, ModelVersion

MAX_TEST_SETS = 50
MAX_TEST_CASES = 50
MAX_TEST_RUNS = 20
OUTCOMES = ('pass', 'fail', 'unsure')


def _clean_text(value, limit, label):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise serializers.ValidationError(f'{label} must be text of 1 to {limit:,} characters.')
    return value.strip()


def _reply_digest(message):
    return hashlib.sha256(str(message.get('content', '')).encode()).hexdigest()


class ReplyRatingInput(serializers.Serializer):
    message_index = serializers.IntegerField(min_value=0)
    rating = serializers.ChoiceField(choices=ChatReplyRating.Rating.choices, allow_null=True)


class ConversationSerializer(serializers.ModelSerializer):
    reply_ratings = serializers.SerializerMethodField()

    class Meta:
        model = ChatConversation
        fields = ['conversation_id', 'title', 'messages', 'reply_ratings', 'configuration', 'revision_no', 'created_at', 'updated_at']
        read_only_fields = ['conversation_id', 'created_at', 'updated_at']

    def get_reply_ratings(self, conversation):
        """Ratings of the replies as they read now; those of edited or replaced replies are left out."""
        messages = conversation.messages
        return [{'message_index': item.message_index, 'rating': item.rating}
                for item in sorted(conversation.reply_ratings.all(), key=lambda item: item.message_index)
                if item.message_index < len(messages) and _reply_digest(messages[item.message_index]) == item.reply_digest]

    def validate_messages(self, value):
        try:
            if not isinstance(value, list):
                raise ValueError('Conversation messages must be a list.')
            return validate_messages(value) if value else []
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    def validate_configuration(self, value):
        if not isinstance(value, dict):
            raise serializers.ValidationError('Conversation configuration must be an object.')
        data = {**value, 'messages': [{'role': 'user', 'content': 'validation'}]}
        data.pop('system_prompt', None)
        data.pop('compare_model', None)
        data.pop('compare_device', None)
        branches = data.pop('branches', [])
        slot = data.pop('branch_slot', len(branches) if isinstance(branches, list) else 0)
        if not isinstance(branches, list) or len(branches) > 8:
            raise serializers.ValidationError('Keep at most 8 earlier conversation versions.')
        try:
            for version in branches:
                validate_messages(version)
        except ValueError as exc:
            raise serializers.ValidationError('Earlier conversation version: ' + str(exc)) from exc
        if type(slot) is not int or not 0 <= slot <= len(branches):
            raise serializers.ValidationError('branch_slot must point inside the conversation versions.')
        serializers.ChoiceField(choices=['blind', 'base-trained']).run_validation(data.pop('comparison_mode', 'blind'))
        form = CompletionInput(data=data)
        form.is_valid(raise_exception=True)
        for identifier in filter(None, [value.get('model'), value.get('compare_model')]):
            try:
                identifier = serializers.UUIDField().run_validation(identifier)
                exists = get_accessible_queryset(ModelVersion).filter(model_version_id=identifier).exists()
                if not exists:
                    _external_inference().resolve(identifier, get_active_tenant(), get_active_project())
                    exists = True
            except (ValueError, TypeError, serializers.ValidationError):
                exists = False
            if not exists:
                raise serializers.ValidationError('Select an accessible model version.')
        if value.get('image_artifact'):
            from modelanvil.runners.training.vlm_data import read_image
            try:
                read_image(value['image_artifact'], get_active_tenant(), get_active_project())
            except ValueError as exc:
                raise serializers.ValidationError(str(exc)) from exc
            if value.get('system_prompt') or value.get('compare_model') or value.get('comparison_mode') == 'base-trained':
                raise serializers.ValidationError('Vision conversations support single-model visual questions without system prompts.')
        prompt = value.get('system_prompt', '')
        if not isinstance(prompt, str) or len(prompt) > 8000:
            raise serializers.ValidationError('System prompt must fit within 8,000 characters.')
        return value


class ConversationViewSet(TenantScopedViewSet):
    queryset = ChatConversation.objects.prefetch_related('reply_ratings')
    serializer_class = ConversationSerializer
    lookup_field = 'conversation_id'
    http_method_names = ['get', 'post', 'patch', 'delete', 'head', 'options']

    def get_queryset(self):
        from modelanvil.identity.models import Role, role_at_least
        queryset = super().get_queryset()
        if not role_at_least(self.request.modelanvil_role, Role.MANAGER):
            from modelanvil.annotation.models import LabelingCampaign
            formal = LabelingCampaign.all_objects.filter(tenant_id=get_active_tenant(), configuration__origin='formal_preference')
            queryset = queryset.exclude(comparisons__review_campaign__in=formal)
        return queryset

    def perform_create(self, serializer):
        serializer.save(tenant_id=get_active_tenant(), project=selected_project(), revision_no=1)

    def perform_update(self, serializer):
        from django.db import transaction
        from modelanvil.core.exceptions import WorkflowConflict
        with transaction.atomic():
            current = self.get_queryset().select_for_update().get(pk=serializer.instance.pk)
            if serializer.validated_data.get('revision_no') != current.revision_no:
                raise WorkflowConflict('This conversation changed; refresh before saving.')
            serializer.instance = current
            serializer.save(revision_no=current.revision_no + 1)

    def destroy(self, request, *args, **kwargs):
        """Delete a chat with its comparisons and pictures. A comparison in a review stays there, and the answer names the review."""
        from modelanvil.core.models import record_audit
        from modelanvil.ops import deletion
        from modelanvil.runners import chat_removal
        chat = self.get_object()
        reviews = chat_removal.reviewed(chat)
        record_audit('chat.delete', 'chat_conversation', chat.conversation_id, input_snapshot={'comparisons_kept': len(reviews)})
        deletion.carry_out(chat_removal.KIND, chat.conversation_id, chat.project)
        return Response({'kept_in_reviews': reviews}) if reviews else Response(status=204)

    @action(detail=True, methods=['post'], url_path='rate-reply')
    def rate_reply(self, request, conversation_id=None):
        """Rate one saved assistant reply up or down; a null rating takes it back."""
        conversation = self.get_object()
        form = ReplyRatingInput(data=request.data)
        form.is_valid(raise_exception=True)
        index, rating = form.validated_data['message_index'], form.validated_data['rating']
        if index >= len(conversation.messages) or conversation.messages[index].get('role') != 'assistant':
            raise serializers.ValidationError({'message_index': 'Choose a saved reply of the model.'})
        turn = {'tenant_id': conversation.tenant_id, 'conversation': conversation, 'message_index': index,
                'reply_digest': _reply_digest(conversation.messages[index])}
        if rating is None:
            ChatReplyRating.all_objects.filter(**turn).delete()
        else:
            ChatReplyRating.all_objects.update_or_create(**turn, defaults={'rating': rating, 'recorded_by': str(request.user.pk)})
        return Response(self.get_serializer(self.get_object()).data)


class PresetSerializer(serializers.ModelSerializer):
    name = serializers.CharField(max_length=80, trim_whitespace=True)
    system_prompt = serializers.CharField(max_length=8000, allow_blank=True, required=False, trim_whitespace=False)
    temperature = serializers.FloatField(min_value=0, max_value=2, required=False)
    max_tokens = serializers.IntegerField(min_value=1, max_value=256, required=False)
    seed = serializers.IntegerField(min_value=0, max_value=2147483647, required=False)
    prompt_format = serializers.ChoiceField(choices=['model', 'plain', 'chatml'], required=False)

    class Meta:
        model = ChatPreset
        fields = [
            'preset_id', 'name', 'description', 'system_prompt', 'temperature',
            'max_tokens', 'seed', 'prompt_format', 'created_at', 'updated_at',
        ]
        read_only_fields = ['preset_id', 'created_at', 'updated_at']

    def validate(self, attrs):
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported preset fields: ' + ', '.join(sorted(unknown)))
        if 'temperature' in attrs and not math.isfinite(attrs['temperature']):
            raise serializers.ValidationError('Temperature must be finite.')
        if not attrs.get('name', getattr(self.instance, 'name', '')).strip():
            raise serializers.ValidationError('Name the preset.')
        return attrs


class PresetViewSet(TenantScopedViewSet):
    """Named chat settings shared within the active project."""
    queryset = ChatPreset.objects.all()
    serializer_class = PresetSerializer
    lookup_field = 'preset_id'
    http_method_names = ['get', 'post', 'patch', 'delete', 'head', 'options']
    pagination_class = None

    def get_queryset(self):
        return super().get_queryset().filter(project=selected_project())

    def _save(self, serializer, **extra):
        from django.db import transaction
        try:
            with transaction.atomic():
                serializer.save(**extra)
        except IntegrityError:
            raise serializers.ValidationError('A preset with this name already exists in this project.') from None

    def perform_create(self, serializer):
        if self.get_queryset().count() >= 100:
            raise serializers.ValidationError('A project can keep at most 100 chat presets.')
        self._save(serializer, tenant_id=get_active_tenant(), project=selected_project(), created_by=str(self.request.user.pk))

    def perform_update(self, serializer):
        self._save(serializer)


class TestSetSerializer(serializers.ModelSerializer):
    name = serializers.CharField(max_length=80, trim_whitespace=True)
    job = serializers.CharField(max_length=1500, trim_whitespace=True)
    rules = serializers.CharField(max_length=2000, allow_blank=True, required=False, trim_whitespace=True)
    cases = serializers.JSONField()

    class Meta:
        model = ConversationTestSet
        fields = ['set_id', 'name', 'job', 'rules', 'cases', 'runs', 'created_at', 'updated_at']
        read_only_fields = ['set_id', 'runs', 'created_at', 'updated_at']

    def validate_cases(self, value):
        if not isinstance(value, list) or not 1 <= len(value) <= MAX_TEST_CASES:
            raise serializers.ValidationError(f'A test set holds 1 to {MAX_TEST_CASES} conversations.')
        cases, seen = [], set()
        for item in value:
            if not isinstance(item, dict) or set(item) - {'id', 'kind', 'varied', 'turns'}:
                raise serializers.ValidationError('Each conversation has id, kind, varied and turns.')
            identifier = _clean_text(item.get('id'), 40, 'Conversation id')
            if identifier in seen:
                raise serializers.ValidationError('Conversation ids must be unique.')
            seen.add(identifier)
            turns = item.get('turns')
            if not isinstance(turns, list) or not 1 <= len(turns) <= 3:
                raise serializers.ValidationError('Each conversation has 1 to 3 user turns.')
            kind = item.get('kind', 'help')
            if kind not in ('help', 'decline'):
                raise serializers.ValidationError('Conversation kind is help or decline.')
            cases.append({
                'id': identifier, 'kind': kind, 'varied': str(item.get('varied', ''))[:200],
                'turns': [_clean_text(turn, 2000, 'A user turn') for turn in turns],
            })
        return cases

    def validate(self, attrs):
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported test set fields: ' + ', '.join(sorted(unknown)))
        return attrs


class TestRunInput(serializers.Serializer):
    model_id = serializers.CharField(max_length=64)
    model_name = serializers.CharField(max_length=180)
    judge_name = serializers.CharField(max_length=180, required=False, allow_blank=True)
    results = serializers.ListField(child=serializers.DictField(), min_length=1, max_length=MAX_TEST_CASES)


class TestSetViewSet(TenantScopedViewSet):
    """Regression sets: the same simulated conversations, replayed and graded for every model version."""
    queryset = ConversationTestSet.objects.all()
    serializer_class = TestSetSerializer
    lookup_field = 'set_id'
    http_method_names = ['get', 'post', 'delete', 'head', 'options']
    pagination_class = None

    def get_queryset(self):
        return super().get_queryset().filter(project=selected_project())

    def perform_create(self, serializer):
        if self.get_queryset().count() >= MAX_TEST_SETS:
            raise serializers.ValidationError(f'A project keeps at most {MAX_TEST_SETS} test sets.')
        from django.db import transaction
        try:
            with transaction.atomic():
                serializer.save(tenant_id=get_active_tenant(), project=selected_project(), created_by=str(self.request.user.pk))
        except IntegrityError:
            raise serializers.ValidationError('A test set with this name already exists in this project.') from None

    @action(detail=True, methods=['post'])
    def runs(self, request, set_id=None):
        """Record one graded replay. Keeps the most recent runs only."""
        from django.db import transaction
        from django.utils import timezone
        from modelanvil.core.ids import uuid7
        form = TestRunInput(data=request.data)
        form.is_valid(raise_exception=True)
        data = form.validated_data
        with transaction.atomic():
            test_set = self.get_queryset().select_for_update().get(pk=self.get_object().pk)
            known = {case['id'] for case in test_set.cases}
            results, seen = [], set()
            for item in data['results']:
                identifier, outcome = item.get('case_id'), item.get('outcome')
                if identifier not in known or identifier in seen or outcome not in OUTCOMES:
                    raise serializers.ValidationError('Each result names a conversation in this set once, with outcome pass, fail or unsure.')
                seen.add(identifier)
                results.append({
                    'case_id': identifier, 'outcome': outcome,
                    'reply': str(item.get('reply', ''))[:1000], 'reason': str(item.get('reason', ''))[:400],
                })
            run = {
                'run_id': str(uuid7()), 'model_id': data['model_id'], 'model_name': data['model_name'],
                'judge_name': data.get('judge_name', ''), 'at': timezone.now().isoformat(), 'results': results,
            }
            test_set.runs = [*test_set.runs, run][-MAX_TEST_RUNS:]
            test_set.save(update_fields=['runs', 'updated_at'])
        return Response(self.get_serializer(test_set).data, status=201)
