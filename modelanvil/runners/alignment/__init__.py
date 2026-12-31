"""Preference, reward model, RLHF, and verifier RL alignment module (WP-11 / TECH-018-019)."""
from .preferences import PreferencePair, PreferenceDataset, build_preference_dataset_from_records

# The standalone PyTorch workers use the pure preference helpers without
# loading Django's model registry. Keep the original public engine imports.
_ENGINES = {
    "DPOEngine": "dpo", "RewardModelEngine": "reward_model", "RLHFOrchestrator": "rlhf",
    "VerifierEngine": "verifier", "evaluate_alignment_release_gate": "release_gate",
    "AlignmentReleaseGateResult": "release_gate",
}


def __getattr__(name):
    from importlib import import_module
    if name not in _ENGINES:
        raise AttributeError(name)
    value = getattr(import_module(f".{_ENGINES[name]}", __name__), name)
    globals()[name] = value
    return value


__all__ = ["PreferencePair", "PreferenceDataset", "build_preference_dataset_from_records", *_ENGINES]
