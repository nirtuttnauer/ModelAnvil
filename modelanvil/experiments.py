"""Every experiment ModelAnvil ships, in one list.

An experiment is off until an operator sets ``MODELANVIL_EXPERIMENTAL_<NAME>=1``. Each one says what it
is for, who decides about it, what evidence that decision needs and by when. After the end date the tests
fail until somebody turns the feature on for everyone, removes it, or adds an extension with a reason.

Code asks ``enabled('CANARY')`` and never reads the variable itself; ``modelanvil/test_experiments.py``
checks that. ``python scripts/experiments_page.py`` writes the list to docs/engineering/experiments.md.

Nothing here needs Django, because settings.py reads its flags from this file.
"""
import os
from dataclasses import dataclass
from datetime import date

PREFIX = 'MODELANVIL_EXPERIMENTAL_'


@dataclass(frozen=True)
class Extension:
    until: date
    reason: str


@dataclass(frozen=True)
class Experiment:
    name: str
    title: str
    purpose: str
    evidence: str  # what has to be shown before it becomes a normal feature
    decide_by: date
    guide: str = ''  # path below docs/engineering
    needs: tuple[str, ...] = ()  # other experiments that must be on too
    owner: str = 'nirtuttnauer'  # GitHub login of the person who decides
    extensions: tuple[Extension, ...] = ()

    @property
    def variable(self):
        return PREFIX + self.name

    @property
    def ends(self):
        return self.extensions[-1].until if self.extensions else self.decide_by


_ALL = (
    Experiment('KEEP_CHAT_LOADED', 'Keep fine-tuned chat models loaded',
               'Fine-tuned models stay in memory between chat replies instead of loading again for each one.',
               'It is faster, no workspace ever gets another one\'s model or prompt cache, and memory is given back when '
               'training or another model needs it.',
               date(2027, 3, 31)),
    Experiment('MODEL_MEMORY', 'Model memory',
               'A record of what each live version of a deployment learned and why it went live.',
               'Expired questions and answers are removed on schedule without anyone opening the page.',
               date(2027, 3, 31), 'deployments.md'),
    Experiment('SCALE_TRAINING', 'Train imported models of any size',
               'Fine-tune any imported Hugging Face language model with mixed precision, LoRA or QLoRA, and several GPUs.',
               'Complete recorded builds on an Apple GPU and on an NVIDIA GPU, each with a memory estimate that held.',
               date(2027, 6, 30), 'scale-training.md'),
    Experiment('GGUF_GPU', 'GGUF chat on NVIDIA GPUs',
               'Run GGUF models on an NVIDIA GPU with an engine built with CUDA.',
               'A recorded benchmark on a real NVIDIA computer, with the same answers as the processor.',
               date(2027, 6, 30), 'accelerator-support.md'),
    Experiment('KERNELS', 'Faster processor kernels',
               'Hand-tuned kernels and a chat state cache for GGUF models that run on the processor.',
               'A repeatable gain on the fixed benchmark on ordinary computers, with unchanged answer quality.',
               date(2027, 6, 30)),
    Experiment('CANARY', 'Canary rollouts',
               'A new version answers a small share of live traffic before it takes over or is rolled back.',
               'A bad version is caught and rolled back on real traffic, and a good one is promoted only by a person.',
               date(2027, 6, 30), 'deployments.md'),
    Experiment('SELF_TRAINING', 'Self-improving deployments',
               'A deployment retrains on the corrections in its failure inbox and proposes the result.',
               'Several rounds on real corrections score better on blind cases, with no loss on older ones.',
               date(2027, 6, 30), 'deployments.md'),
    Experiment('DISTILLATION', 'Learn from a bigger model',
               'A small model learns from the full output of a bigger teacher model, not only from its text.',
               'It beats ordinary fine-tuning on the same examples in a blind test.',
               date(2027, 6, 30), 'distillation.md'),
    Experiment('HOME_TRAINING', 'Train on another computer at home',
               'Send a training run to a second computer on the same network.',
               'A recorded run between two physical computers that saves time and gives the same weights.',
               date(2027, 9, 30), 'home-training.md', ('SCALE_TRAINING',)),
    Experiment('PHONE_HELPER', 'Phones as evaluation helpers',
               'A phone on the home network answers evaluation cases in its browser.',
               'A recorded evaluation on a physical phone that matches the computer\'s answers.',
               date(2027, 9, 30), 'phone-helper.md'),
    Experiment('CLUSTER_CONNECTORS', 'Kubernetes and Slurm',
               'Start training workers on a GPU cluster the team already runs.',
               'A complete training run on a real Kubernetes cluster and on a real Slurm cluster.',
               date(2027, 9, 30), 'cluster-connectors.md'),
    Experiment('EXCHANGE', 'Model exchange',
               'Projects in one organization share finished models with each other.',
               'Two teams use a shared model, and the licence of its base model is checked before sharing.',
               date(2027, 9, 30), 'model-passport.md'),
    Experiment('PUBLIC_MODELS', 'Public models',
               'Publish a shared model for anyone who can reach the server, with its scores checked again.',
               'The exchange has graduated, and a published page is shown to contain no private data.',
               date(2027, 9, 30), 'model-passport.md', ('EXCHANGE',)),
)
EXPERIMENTS = {experiment.name: experiment for experiment in _ALL}


def variable(name):
    """The environment variable (and Django setting) that turns an experiment on."""
    return EXPERIMENTS[name].variable


def from_environment(environ=None):
    """{variable: on or off} for every experiment. settings.py turns these into settings."""
    environ = os.environ if environ is None else environ
    return {experiment.variable: environ.get(experiment.variable) == '1' for experiment in _ALL}


def enabled(name, environ=None):
    """Whether an experiment is on. An explicit ``environ`` wins over the Django settings."""
    flag = variable(name)
    if environ is None:
        from django.conf import settings
        if settings.configured:
            return getattr(settings, flag, False) is True
    return from_environment(environ)[flag]
