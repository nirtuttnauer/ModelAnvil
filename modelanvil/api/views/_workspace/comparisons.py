"""Blind and base-vs-trained chat comparison endpoints."""
import hashlib
import secrets

from django.db import transaction
from rest_framework import serializers
from rest_framework.decorators import action
from rest_framework.response import Response

from modelanvil.api.views._workspace.common import _external_inference, selected_project
from modelanvil.api.views._workspace.conversations import ConversationViewSet
from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.builds import names
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.models import get_accessible_queryset
from modelanvil.runners.inference import validate_messages
from modelanvil.runners.models import ChatComparison, InferenceRequest, ModelVersion


class ComparisonInput(serializers.Serializer):
    conversation_id = serializers.UUIDField()
    messages = serializers.JSONField()
    responses = serializers.ListField(child=serializers.DictField(), min_length=2, max_length=2)


class ComparisonSerializer(serializers.ModelSerializer):
    review_campaign_id = serializers.UUIDField(source='review_campaign.campaign_id', read_only=True, allow_null=True)
    conversation_id = serializers.UUIDField(source='conversation.conversation_id', read_only=True, allow_null=True)
    sides = serializers.SerializerMethodField()
    review_eligible = serializers.SerializerMethodField()

    def get_review_eligible(self, comparison):
        return comparison.first_request.model_version_id is not None and comparison.second_request.model_version_id is not None

    def get_sides(self, comparison):
        roles = {}
        if self.context.get('request') and self.context['request'].query_params.get('view') == 'base-trained':
            from django.db.models import Q
            from modelanvil.runners.models import TrainingRun
            first, second = comparison.first_request.model_version_id, comparison.second_request.model_version_id
            lineage = get_accessible_queryset(TrainingRun).filter(status='completed', job__status='succeeded').filter(
                Q(base_model_version_id=first, output_model_version_id=second)
                | Q(base_model_version_id=second, output_model_version_id=first)
            ).first()
            if lineage and first is not None and second is not None:
                roles = {lineage.base_model_version_id: 'base', lineage.output_model_version_id: 'trained'}
        sides = []
        for label, first in (('A', comparison.first_is_a), ('B', not comparison.first_is_a)):
            request = comparison.first_request if first else comparison.second_request
            value = {'label': label, 'text': comparison.first_text if first else comparison.second_text}
            if comparison.vote or roles:
                value.update(
                    model=str(request.model_version.model_version_id) if request.model_version_id is not None else request.provider_snapshot['id'],
                    name=request.model_version.model.name if request.model_version_id is not None else request.provider_snapshot['name'],
                    built_version=names.built(request.model_version),
                    destination=request.provider_snapshot.get('endpoint', 'local execution host'),
                    credential_id=request.provider_snapshot.get('credential_id'),
                    requested_model=request.provider_snapshot.get('model'),
                    reported_model=request.provider_snapshot.get('reported_model'),
                    usage=request.usage,
                    elapsed_seconds=request.elapsed_seconds,
                    configuration=request.configuration,
                )
            if roles:
                value['role'] = roles[request.model_version_id]
            sides.append(value)
        return sides

    class Meta:
        model = ChatComparison
        fields = [
            'comparison_id', 'conversation_id', 'messages', 'sides', 'vote',
            'created_at', 'voted_at', 'review_campaign_id', 'review_eligible',
        ]
        read_only_fields = fields


def _validate_comparison_responses(responses, messages, *, request, project):
    from modelanvil.runners.training.runtime import digest
    expected_input_digest = digest(messages)
    results = []
    for response in responses:
        if set(response) != {'request_id', 'text'} or not isinstance(response['text'], str) or len(response['text']) > 32000:
            raise ValueError('Each response needs its request ID and bounded actual output text.')
        identifier = serializers.UUIDField().run_validation(response['request_id'])
        record = InferenceRequest.all_objects.filter(
            request_id=identifier, tenant_id=get_active_tenant(),
            project=project, principal_id=str(request.user.pk), status='completed',
        ).first()
        if (
            record is None
            or not _external_inference().accessible_request(record, get_active_tenant(), project.pk)
            or record.input_digest != expected_input_digest
        ):
            raise ValueError('Use your completed requests for exactly the same comparison input.')
        if record.configuration.get('image_artifact'):
            raise ValueError('Image responses require a separate visual review workflow; text comparisons are unsupported.')
        expected = hashlib.sha256(response['text'].encode()).hexdigest() if response['text'] else ''
        if expected != record.output_digest:
            raise ValueError('Comparison output differs from its measured inference request.')
        results.append((record, response['text']))
    return sorted(results, key=lambda item: str(item[0].request_id))


def _look_up_names(comparisons):
    names.fill([asked.model_version for one in comparisons for asked in (one.first_request, one.second_request)])


class ComparisonViewSet(TenantScopedViewSet):
    queryset = ChatComparison.objects.select_related(
        'conversation', 'first_request__model_version__model', 'second_request__model_version__model',
    )
    serializer_class = ComparisonSerializer
    lookup_field = 'comparison_id'
    http_method_names = ['get', 'post', 'head', 'options']

    def paginate_queryset(self, queryset):
        rows = super().paginate_queryset(queryset)
        _look_up_names(rows or [])
        return rows

    def get_queryset(self):
        selected_project()
        from django.db.models import Q
        from modelanvil.identity.models import Role, role_at_least
        versions = get_accessible_queryset(ModelVersion).values('pk')
        targets = [value['id'] for value in _external_inference().catalog(get_active_tenant(), get_active_project())]
        queryset = super().get_queryset().filter(
            Q(first_request__model_version_id__in=versions)
            | Q(first_request__model_version__isnull=True, first_request__provider_snapshot__id__in=targets),
            Q(second_request__model_version_id__in=versions)
            | Q(second_request__model_version__isnull=True, second_request__provider_snapshot__id__in=targets),
        )
        if not role_at_least(self.request.modelanvil_role, Role.MANAGER):
            from modelanvil.annotation.models import LabelingCampaign
            formal = LabelingCampaign.all_objects.filter(tenant_id=get_active_tenant(), configuration__origin='formal_preference')
            queryset = queryset.exclude(
                Q(review_campaign__in=formal) | Q(conversation__comparisons__review_campaign__in=formal)
            )
        return queryset

    def create(self, request):
        from modelanvil.runners.inference import generation_configuration
        project = selected_project()
        form = ComparisonInput(data=request.data)
        form.is_valid(raise_exception=True)
        value = form.validated_data
        try:
            messages = validate_messages(value['messages'])
            conversation = ConversationViewSet.queryset.filter(
                tenant_id=get_active_tenant(), project=project, conversation_id=value['conversation_id'],
            ).first()
            if conversation is None:
                raise ValueError('Select a conversation in this project.')
            (first, first_text), (second, second_text) = _validate_comparison_responses(
                value['responses'], messages, request=request, project=project,
            )
            first_id = str(first.model_version_id) if first.model_version_id is not None else first.provider_snapshot['id']
            second_id = str(second.model_version_id) if second.model_version_id is not None else second.provider_snapshot['id']
            if first.pk == second.pk or first_id == second_id:
                raise ValueError('Compare two distinct model versions and requests.')
            if generation_configuration(first.configuration) != generation_configuration(second.configuration):
                raise ValueError('Comparison generation settings must match; devices may differ.')
            with transaction.atomic():
                comparison, created = ChatComparison.all_objects.get_or_create(
                    first_request=first, second_request=second,
                    defaults={
                        'tenant_id': get_active_tenant(), 'project': project, 'conversation': conversation,
                        'first_text': first_text, 'second_text': second_text,
                        'first_is_a': bool(secrets.randbelow(2)), 'messages': messages,
                    },
                )
                if comparison.conversation_id != conversation.pk:
                    raise ValueError('This response pair is already saved to another conversation.')
            return Response(self.get_serializer(comparison).data, status=201 if created else 200)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    @action(detail=True, methods=['post'], url_path='review-batch')
    def review_batch(self, request, comparison_id=None):
        from modelanvil.annotation.arena_review import review_comparison
        try:
            campaign, created = review_comparison(self.get_object())
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        if created:
            record_audit(
                'comparison.review', 'chat_comparison', self.get_object().comparison_id,
                actor_id=request.modelanvil_actor_id, actor_kind=request.modelanvil_actor_kind,
                input_snapshot={'campaign_id': str(campaign.campaign_id), 'qualification': 'awaiting_independent_human_review'},
            )
        return Response({'campaign_id': str(campaign.campaign_id), 'status': 'awaiting_independent_human_review'}, status=201 if created else 200)

    @action(detail=False, methods=['get'])
    def leaderboard(self, request):
        """Rank models by the blind votes this person can see in the project."""
        from modelanvil.runners.arena import Battle, leaderboard

        def identity(record):
            if record.model_version_id is not None:
                version = record.model_version
                technical = f'{version.model.name} · v{version.revision_no}' if version.revision_no > 1 else version.model.name
                label = names.text(names.built(version), technical)
                return str(version.model_version_id), label
            return record.provider_snapshot['id'], record.provider_snapshot.get('name') or record.provider_snapshot['id']

        labels, battles = {}, []
        comparisons = list(self.get_queryset().exclude(vote='').order_by('voted_at', 'pk'))
        _look_up_names(comparisons)
        for comparison in comparisons:
            (first, first_name), (second, second_name) = identity(comparison.first_request), identity(comparison.second_request)
            labels[first], labels[second] = first_name, second_name
            vote = comparison.vote
            if vote in ('A', 'B'):
                vote = 'first' if (vote == 'A') == comparison.first_is_a else 'second'
            battles.append(Battle(first, second, vote, comparison.voted_at))
        return Response(leaderboard(battles, labels))

    @action(detail=True, methods=['post'])
    def vote(self, request, *args, **kwargs):
        from django.utils import timezone
        from modelanvil.core.exceptions import WorkflowConflict
        choice = serializers.ChoiceField(choices=['A', 'B', 'tie', 'neither']).run_validation(request.data.get('vote'))
        with transaction.atomic():
            comparison = self.get_queryset().select_for_update(of=('self',)).get(pk=self.get_object().pk)
            if comparison.vote:
                if comparison.vote != choice or comparison.voter_id != str(request.user.pk):
                    raise WorkflowConflict('This comparison already has a recorded preference.')
            else:
                comparison.vote, comparison.voter_id, comparison.voted_at = choice, str(request.user.pk), timezone.now()
                comparison.save(update_fields=['vote', 'voter_id', 'voted_at', 'updated_at'])
        return Response(self.get_serializer(comparison).data)
