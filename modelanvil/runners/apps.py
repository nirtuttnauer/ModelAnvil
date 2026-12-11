from django.apps import AppConfig


class RunnersConfig(AppConfig):
    name = "modelanvil.runners"
    label = "runners"

    def ready(self):
        from django.db.models.signals import pre_delete

        from modelanvil.runners.models import SelfImprovementPolicy
        from modelanvil.runners.self_improvement import retire_policy_key
        pre_delete.connect(retire_policy_key, sender=SelfImprovementPolicy, dispatch_uid="self_improvement_retire_key")
