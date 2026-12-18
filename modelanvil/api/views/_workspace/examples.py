"""Saved chat examples and captured traffic exchanges."""
import json

from rest_framework import serializers, status
from rest_framework.decorators import action
from rest_framework.response import Response

from modelanvil.api.views._workspace.common import selected_project
from modelanvil.api.views._workspace.conversations import ConversationViewSet
from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.core.tenancy import get_active_tenant
from modelanvil.runners import traffic_capture
from modelanvil.runners.inference import validate_messages
from modelanvil.runners.models import CapturedExchange, ChatExample, ChatReplyRating, TrafficCapture

MAX_CHAT_EXAMPLES = 1000


class ExampleSerializer(serializers.ModelSerializer):
    conversation_id = serializers.UUIDField(required=False, allow_null=True, write_only=True)
    source_conversation_id = serializers.UUIDField(source='conversation.conversation_id', read_only=True, allow_null=True)
    model_name = serializers.CharField(max_length=180, allow_blank=True, required=False)

    class Meta:
        model = ChatExample
        fields = ['example_id', 'messages', 'conversation_id', 'source_conversation_id', 'model_name', 'edited', 'created_at']
        read_only_fields = ['example_id', 'source_conversation_id', 'created_at']

    def validate_messages(self, value):
        try:
            messages = validate_messages(value)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        if messages[-1]['role'] != 'assistant' or not any(m['role'] == 'user' for m in messages):
            raise serializers.ValidationError('A training example needs at least one user message and ends with the assistant reply.')
        return messages

    def validate(self, attrs):
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported example fields: ' + ', '.join(sorted(unknown)))
        identifier = attrs.pop('conversation_id', None)
        if identifier is not None:
            conversation = ConversationViewSet.queryset.filter(
                tenant_id=get_active_tenant(), project=selected_project(), conversation_id=identifier,
            ).first()
            if conversation is None:
                raise serializers.ValidationError('Select a conversation in this project.')
            attrs['conversation'] = conversation
        return attrs


class ExampleViewSet(TenantScopedViewSet):
    """Chat replies saved as training records, ready to download or fine-tune on."""
    queryset = ChatExample.objects.select_related('conversation')
    serializer_class = ExampleSerializer
    lookup_field = 'example_id'
    http_method_names = ['get', 'post', 'delete', 'head', 'options']
    pagination_class = None

    def get_queryset(self):
        return super().get_queryset().filter(project=selected_project())

    def perform_create(self, serializer):
        if self.get_queryset().count() >= MAX_CHAT_EXAMPLES:
            raise serializers.ValidationError(
                f'A project keeps at most {MAX_CHAT_EXAMPLES:,} saved examples. Download and remove some first.'
            )
        serializer.save(tenant_id=get_active_tenant(), project=selected_project(), created_by=str(self.request.user.pk))

    @action(detail=False, methods=['get'])
    def export(self, request):
        """JSONL in the role-preserving {"messages": [...]} shape the fine-tuning import accepts."""
        from django.http import HttpResponse
        rows = self.get_queryset().order_by('created_at', 'pk')
        body = ''.join(json.dumps({'messages': row.messages}, ensure_ascii=False) + '\n' for row in rows)
        response = HttpResponse(body.encode(), content_type='application/x-ndjson; charset=utf-8')
        response['Content-Disposition'] = 'attachment; filename="chat-examples.jsonl"'
        return response


class CapturedExchangeSerializer(serializers.ModelSerializer):
    class Meta:
        model = CapturedExchange
        fields = ['exchange_id', 'model_ref', 'model_name', 'messages', 'reply', 'usage', 'elapsed_seconds', 'status', 'created_at']
        read_only_fields = fields


class CaptureSettingsInput(serializers.Serializer):
    enabled = serializers.BooleanField()
    model_ids = serializers.ListField(child=serializers.CharField(max_length=64), max_length=20)

    def validate(self, attrs):
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported capture fields: ' + ', '.join(sorted(unknown)))
        if attrs['enabled'] and not attrs['model_ids']:
            raise serializers.ValidationError('Pick at least one model to record.')
        return attrs


class KeepInput(serializers.Serializer):
    reply = serializers.CharField(required=False, max_length=20000, trim_whitespace=False)


class CapturedExchangeViewSet(TenantScopedViewSet):
    """Replies recorded from your app's traffic, reviewed one by one into training examples."""
    queryset = CapturedExchange.objects.all()
    serializer_class = CapturedExchangeSerializer
    lookup_field = 'exchange_id'
    http_method_names = ['get', 'post', 'put', 'delete', 'head', 'options']

    def get_queryset(self):
        rows = super().get_queryset().filter(project=selected_project())
        status = self.request.query_params.get('status')
        return rows.filter(status=status) if status in {'new', 'kept', 'dismissed'} else rows

    def create(self, request, *args, **kwargs):
        from rest_framework.exceptions import MethodNotAllowed
        raise MethodNotAllowed('POST')

    @action(detail=False, methods=['get', 'put'], url_path='settings')
    def capture_settings(self, request):
        project = selected_project()
        setting = TrafficCapture.objects.filter(tenant_id=get_active_tenant(), project=project).first()
        if request.method == 'PUT':
            form = CaptureSettingsInput(data=request.data)
            form.is_valid(raise_exception=True)
            setting, _ = TrafficCapture.objects.update_or_create(
                tenant_id=get_active_tenant(), project=project,
                defaults={**form.validated_data, 'updated_by': str(request.user.pk)},
            )
        from django.db.models import Count
        counts = {
            row['status']: row['n']
            for row in CapturedExchange.objects.filter(tenant_id=get_active_tenant(), project=project)
            .values('status')
            .annotate(n=Count('pk'))
        }
        return Response({
            'enabled': bool(setting and setting.enabled),
            'model_ids': setting.model_ids if setting else [],
            'counts': {key: counts.get(key, 0) for key in ('new', 'kept', 'dismissed')},
            'limit': traffic_capture.MAX_CAPTURED,
        })

    @action(detail=True, methods=['post'])
    def keep(self, request, exchange_id=None):
        """Save as a chat training example, optionally with a corrected reply."""
        row = self.get_object()
        form = KeepInput(data=request.data)
        form.is_valid(raise_exception=True)
        reply = form.validated_data.get('reply', row.reply)
        example = ExampleSerializer(data={
            'messages': [*row.messages, {'role': 'assistant', 'content': reply}],
            'model_name': f'Captured from {row.model_name}'[:180] if row.model_name else 'Captured traffic',
        })
        example.is_valid(raise_exception=True)
        examples = ExampleViewSet.queryset.filter(tenant_id=get_active_tenant(), project=row.project)
        if examples.count() >= MAX_CHAT_EXAMPLES:
            raise serializers.ValidationError(
                f'A project keeps at most {MAX_CHAT_EXAMPLES:,} saved examples. Download and remove some first.'
            )
        saved = example.save(
            tenant_id=get_active_tenant(), project=row.project,
            created_by=str(request.user.pk), edited=reply != row.reply,
        )
        row.status = 'kept'
        row.save(update_fields=['status', 'updated_at'])
        return Response({**self.get_serializer(row).data, 'example_id': str(saved.example_id)})

    @action(detail=True, methods=['post'])
    def dismiss(self, request, exchange_id=None):
        row = self.get_object()
        row.status = 'dismissed'
        row.save(update_fields=['status', 'updated_at'])
        return Response(self.get_serializer(row).data)

    @action(detail=False, methods=['post'])
    def clear(self, request):
        """Delete every recorded exchange that was not kept. Kept ones already live on as training examples."""
        deleted, _ = self.get_queryset().exclude(status='kept').delete()
        return Response({'deleted': deleted})


class ChatReplyRatingSerializer(serializers.ModelSerializer):
    class Meta:
        model = ChatReplyRating
        fields = ['rating_id', 'conversation_id', 'message_index', 'rating', 'model_name', 'recorded_by', 'created_at', 'updated_at']
        read_only_fields = ['rating_id', 'recorded_by', 'created_at', 'updated_at']


class ChatReplyRatingViewSet(TenantScopedViewSet):
    """Thumbs up/down per reply; posting the same turn again replaces its rating."""
    queryset = ChatReplyRating.objects.all()
    serializer_class = ChatReplyRatingSerializer
    lookup_field = 'rating_id'
    http_method_names = ['get', 'post', 'delete', 'head', 'options']
    pagination_class = None

    def get_queryset(self):
        rows = super().get_queryset().filter(project=selected_project())
        conversation = self.request.query_params.get('conversation_id')
        return rows.filter(conversation_id=conversation) if conversation else rows

    @action(detail=False, methods=['get'])
    def summary(self, request):
        """Helpful / not-helpful counts per conversation in this project."""
        from django.db.models import Count, Q
        rows = self.get_queryset().values('conversation_id').annotate(
            up=Count('pk', filter=Q(rating=ChatReplyRating.Rating.UP)),
            down=Count('pk', filter=Q(rating=ChatReplyRating.Rating.DOWN))).order_by('conversation_id')
        return Response([{**row, 'total': row['up'] + row['down']} for row in rows])

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        values = serializer.validated_data
        record, created = ChatReplyRating.all_objects.update_or_create(
            tenant_id=get_active_tenant(), conversation_id=values['conversation_id'], message_index=values['message_index'],
            defaults={'project': selected_project(), 'rating': values['rating'],
                      'model_name': values.get('model_name', ''), 'recorded_by': str(request.user.pk)})
        return Response(self.get_serializer(record).data, status=status.HTTP_201_CREATED if created else status.HTTP_200_OK)
