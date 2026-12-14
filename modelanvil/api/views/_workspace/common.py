"""Shared helpers and input serializers for model workspace views."""
import math

from rest_framework import serializers

from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.models import Project
from modelanvil.runners.inference import validate_messages


def _external_inference():
    """Load the opt-in provider client only when a view calls it.

    Importing the API must not load this module. Operators enable providers
    with MODELANVIL_EXTERNAL_PROVIDERS, which defaults to empty.
    """
    from modelanvil.runners import external_inference
    return external_inference


def selected_project():
    project = Project.all_objects.filter(pk=get_active_project(), tenant_id=get_active_tenant()).first()
    if project is None:
        raise serializers.ValidationError({'project': 'Select a project before acquiring or serving models.'})
    return project


class CompletionInput(serializers.Serializer):
    model = serializers.UUIDField()
    image_artifact = serializers.UUIDField(required=False)
    messages = serializers.JSONField()
    max_tokens = serializers.IntegerField(min_value=1, max_value=256, default=128)
    temperature = serializers.FloatField(min_value=0, max_value=2, default=0)
    seed = serializers.IntegerField(min_value=0, max_value=2147483647, default=42)
    device = serializers.CharField(max_length=40, default='cpu')
    stream = serializers.BooleanField(default=False)
    prompt_format = serializers.ChoiceField(choices=['model', 'plain', 'chatml'], default='model')
    stream_options = serializers.JSONField(required=False)

    def validate_messages(self, value):
        try:
            return validate_messages(value)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    def validate(self, attrs):
        if not math.isfinite(attrs['temperature']):
            raise serializers.ValidationError('Temperature must be finite.')
        if attrs.get('image_artifact') is not None and (
            len(attrs['messages']) != 1
            or attrs['messages'][0]['role'] != 'user'
            or len(attrs['messages'][0]['content']) > 512
            or attrs['temperature'] != 0
            or attrs['max_tokens'] > 16
            or attrs['prompt_format'] != 'model'
        ):
            raise serializers.ValidationError(
                'Vision chat requires one question up to 512 characters, native formatting, greedy decoding and 1–16 tokens.'
            )
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported completion options: ' + ', '.join(sorted(unknown)))
        options = attrs.get('stream_options', {})
        if (
            not isinstance(options, dict)
            or set(options) - {'include_usage'}
            or ('include_usage' in options and type(options['include_usage']) is not bool)
        ):
            raise serializers.ValidationError('stream_options supports only include_usage: true/false.')
        return attrs
