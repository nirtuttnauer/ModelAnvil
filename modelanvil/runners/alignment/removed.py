"""Alignment methods that were removed. Runs made with them stay readable."""

REMOVED = {'grpo': 'Learning from checked answers was removed in version 0.3. Runs you already made stay open to read.'}


def refuse_removed(algorithm):
    """Raise when a run would plan, start or resume a removed method."""
    if algorithm in REMOVED:
        raise ValueError(REMOVED[algorithm])
