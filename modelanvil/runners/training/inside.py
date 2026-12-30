"""Looking inside a model while it trains: where the error goes down, which layers learn, and whether it helps on new examples.

A model is one point in a space with a direction for every trained weight. ``look`` measures the error on a flat sheet
through that point. One side of the sheet is the way the gradient pulls, the other is the way the model has been moving.
The gradient is worked out from examples the model trains on and the heights are measured on held-out ones, so the
picture shows whether a step helps on examples it has not seen. Two directions out of millions: a slice, not the whole.

Two rules. Looking never changes a result: the weights go back bit for bit, which is checked, and no random numbers are
taken from the training. And it is never worth stopping a training for: a failure here ends the looking and nothing else.
It takes time: ``training_inside_share`` of the run (MODELANVIL_TRAINING_INSIDE_SHARE, 0 turns it off). A short run may
give up to three times that share, as long as it is not more than a minute in all.

Rows are kept in ``TrainingInsight`` by kind:
    start   the layers, how many weights each has, and the examples the error is watched on
    layers  per layer: the size of the gradient and of the weights, and how far the step moved them against their size
    trend   the error on trained and on held-out examples, and what that says so far
    look    the sheet around the model, filled in from the middle while it is measured
    map     the examples as the model sees them; see ``example_map``
"""
from __future__ import annotations

import contextlib
import logging
import math
import re
import statistics
import time

from django.conf import settings

from modelanvil.runners.training import example_map

logger = logging.getLogger(__name__)

GROUP = 6                 # examples in one group: the gradient's, and the heights'
GROUP_TOKENS = 1536       # and at most so many tokens, padding included
WATCHED = {'train': 12, 'held': 24}  # examples whose error is followed through the run
FEWEST, MOST = 5, 13      # points on a side of the sheet, always odd so that the model is on one
FIRST = 30.0              # seconds the first look may borrow, before the training has earned them
FIRST_SHARE = 0.1         # and at most this much of the time the whole run should take
SHORT = 60.0              # seconds in all for a run so short that its share would come to less
LONGEST = 60.0            # seconds for one look
LAYER_ROWS, TREND_ROWS, LOOK_ROWS = 120, 60, 40  # at most about so many over a whole run
SAY_EVERY = 1.5           # seconds between two saved states of a sheet that is being measured
HOST_ROOM = 2 * 1024 ** 3  # bytes of copies on a computer that trains on its processor
SPARE = 1024 ** 3         # bytes of a GPU left alone
# Two-sided 95% points of Student's t by degrees of freedom.
T95 = (12.71, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
       2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060)


class WeightsMoved(RuntimeError):
    """The weights could not be put back, so the training must not go on with them."""


class _Stop(Exception):
    """Nothing to look at, or the run was cancelled or taken over in the middle of a look."""


def layer_of(name: str) -> str:
    """``base_model.model.model.layers.3.mlp.up_proj.lora_A.default.weight`` -> ``layers.3``; others by their module."""
    found = re.search(r'\blayers\.(\d+)\b', name)
    if found:
        return f'layers.{found[1]}'
    parts = [p for p in name.split('.') if p not in ('base_model', 'model', 'weight', 'bias')]
    return '.'.join(parts) or name


def paired(before, after):
    """How much lower ``after`` is on the same examples, and how far chance alone could take that (95%)."""
    gaps = [a - b for a, b in zip(before, after, strict=True)]
    if len(gaps) < 2:
        return (gaps[0] if gaps else 0.0), None
    return statistics.fmean(gaps), T95[min(len(gaps) - 1, len(T95)) - 1] * statistics.stdev(gaps) / math.sqrt(len(gaps))


def verdict(history):
    """What the held-out error says so far. ``history`` holds {step, train, held}: the error of every watched example.

    learning    the held-out error went down, and still does
    level       it went down, and has stopped doing so
    memorizing  it rose again after its lowest point while the trained examples kept getting easier
    worse       it is higher than at the start
    unsure      the difference is not bigger than chance
    early       nothing to compare with yet
    no_held_out no examples were kept aside
    """
    if not history or not history[-1]['held']:
        return {'code': 'no_held_out' if history else 'early'}
    now, first = history[-1], history[0]
    mean = lambda row, key='held': statistics.fmean(row[key])
    found = {'step': now['step'], 'since': first['step'], 'before': mean(first), 'now': mean(now), 'examples': len(now['held'])}
    if len(history) < 2:
        return {'code': 'early', **found}
    gain, chance = paired(first['held'], now['held'])
    sure = lambda value, spread: spread is not None and abs(value) > spread
    best = min(history, key=mean)
    found.update(gain=gain, chance=chance, best=mean(best), best_step=best['step'])
    rise, spread = paired(now['held'], best['held'])
    if best is not now and best is not first and sure(rise, spread) and mean(now, 'train') < mean(best, 'train'):
        return {'code': 'memorizing', **found}
    if not sure(gain, chance):
        return {'code': 'unsure', **found}
    if gain < 0:
        return {'code': 'worse', **found}
    earlier = history[-1 - max(2, len(history) // 4)] if len(history) >= 6 else first
    return {'code': 'learning' if sure(*paired(earlier['held'], now['held'])) and mean(now) < mean(earlier) else 'level', **found}


def short(value):
    """Six digits are enough to draw, and JSON has no infinity."""
    if isinstance(value, dict):
        return {k: short(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [short(v) for v in value]
    if isinstance(value, float):
        return float(f'{value:.6g}') if math.isfinite(value) else None
    return value


def spread(samples, count):
    """``count`` of them, evenly through the whole list: the same ones every time."""
    if len(samples) <= count:
        return list(samples)
    return [samples[i * len(samples) // count] for i in range(count)]


def _group(samples, device):
    import torch
    long = max(len(s['token_ids']) for s in samples)
    fill = lambda row, value: list(row) + [value] * (long - len(row))
    make = lambda rows: torch.tensor(rows, device=device, dtype=torch.long)
    return (make([fill(s['token_ids'], 0) for s in samples]),
            make([fill([1] * len(s['token_ids']), 0) for s in samples]),
            make([fill(s.get('labels', s['token_ids']), -100) for s in samples]))


def _groups(samples, device):
    """Examples of a like length together, so that little of a group is padding. -> groups, and the order they are in."""
    order = sorted(range(len(samples)), key=lambda i: len(samples[i]['token_ids']))
    groups, part = [], []
    for i in order:
        if part and (len(part) == GROUP or (len(part) + 1) * len(samples[i]['token_ids']) > GROUP_TOKENS):
            groups.append(part)
            part = []
        part.append(i)
    if part:
        groups.append(part)
    return [_group([samples[i] for i in g], device) for g in groups], [i for g in groups for i in g]


def losses(model, group):
    """The mean error per token of every example in the group."""
    import torch.nn.functional as F
    ids, mask, labels = group
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1]
    want = labels[:, 1:]
    each = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), want.reshape(-1), ignore_index=-100, reduction='none')
    return each.view(want.shape).sum(1) / (want != -100).sum(1).clamp_min(1)


def _dot(a, b):
    import torch
    return float(torch.stack([(x * y).sum() for x, y in zip(a, b, strict=True)]).sum())


def share_of_time():
    return min(0.3, max(0.0, float(settings.MODELANVIL.get('training_inside_share', 0.05))))


class Inside:
    """Watches one run. Every method is safe to call at any time: when looking is off, it does nothing."""

    def __init__(self, run, model, samples, held_out, device, *, alive=lambda: True, share=None, clock=time.perf_counter):
        self.run, self.model, self.device, self.alive, self.clock = run, model, device, alive, clock
        self.from_step = run.current_step  # the run's own moves on as it saves checkpoints
        self.share = share_of_time() if share is None else share
        self.on = self.share > 0 and bool(samples)
        self.landscape = self.on
        self.misses, self.spent, self.cost, self.trend_cost, self.far = 0, 0.0, None, 0.0, None
        self.made = 0  # steps since this training started or was taken up again
        self.trends = self.maps = 0.0  # seconds of `spent` that went into trends, and into maps
        self.map_steps = None  # when to make a map; None until the run is far enough to plan it
        self.began = clock()
        self.history, self.trended, self.looked = [], None, None
        self.wanted = False
        if self.on:
            self._safely(self._timed, self._start, samples, held_out or [])

    # ------------------------------------------------------------ keeping

    def _save(self, kind, step, payload):
        from modelanvil.runners.models import TrainingInsight
        return TrainingInsight.all_objects.update_or_create(
            training_run=self.run, kind=kind, step=step,
            defaults={'tenant_id': self.run.tenant_id, 'payload': short(payload)})[0]

    def _safely(self, work, *args):
        """Do something only the picture needs. Three failures in a row and the looking ends."""
        if not self.on:
            return None
        try:
            result = work(*args)
            self.misses = 0
            return result
        except WeightsMoved:
            raise
        except Exception as error:
            self.misses += 1
            logger.warning('Looking inside a training run failed: %s', type(error).__name__)
            self.on = self.misses < 3 and self.cost is not None
            if not self.on:
                try:
                    self._map_failed()  # or the page would wait for a map that never comes
                except Exception as untold:
                    logger.warning('Saving that the map failed did not work: %s', type(untold).__name__)
            return None

    def _start(self, samples, held_out):
        from modelanvil.runners.models import TrainingInsight
        groups = {}
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                groups.setdefault(layer_of(name), []).append(p)
        self.layers = list(groups.values())
        self.examples = samples, held_out
        self.weights = [p for ps in self.layers for p in ps]
        self.bytes = sum(p.numel() * p.element_size() for p in self.weights)
        train, held = spread(samples, WATCHED['train']), spread(held_out, WATCHED['held'])
        self.train_groups, self.train_order = _groups(train, self.device)
        self.held_groups, self.held_order = _groups(held, self.device)
        # One group each for the sheet, of examples from all over the data.
        fit = lambda rows: rows[:max(1, GROUP_TOKENS // max(len(s['token_ids']) for s in rows))]
        self.pull = _group(fit(spread(samples, GROUP)), self.device)
        self.high = _group(fit(spread(held_out, GROUP)), self.device) if len(held_out) > 1 else self.pull
        # An earlier attempt may have gone further than the checkpoint this one starts from.
        TrainingInsight.all_objects.filter(training_run=self.run, step__gt=self.from_step).delete()
        rows = TrainingInsight.all_objects.filter(training_run=self.run, kind='trend').order_by('step')
        self.history = [{'step': r.step, 'train': r.payload['train'], 'held': r.payload['held']} for r in rows]
        if any(len(r['train']) != len(train) or len(r['held']) != len(held) for r in self.history):
            self.history = []
        self.before = self._copy() if self._room() else None
        self.before_step = self.from_step
        self.start = {'layers': list(groups), 'sizes': [sum(p.numel() for p in ps) for ps in self.layers],
                      'watched': {'train': len(train), 'held': len(held)}, 'landscape': 'waiting' if self.before else 'no_room',
                      'gradient_examples': len(self.pull[0]), 'height_examples': len(self.high[0]),
                      'heights': 'held_out' if len(held_out) > 1 else 'trained'}
        known = TrainingInsight.all_objects.filter(training_run=self.run, kind='start').first()
        self.first_step = known.step if known else self.from_step
        if known and known.payload.get('map'):
            self._take_up_map(known.payload['map'])
        self._save('start', self.first_step, self.start)
        self._trend(self.from_step)

    def _say(self, landscape):
        """Why there is no landscape, or that there is one."""
        if self.start['landscape'] != landscape:
            self.start['landscape'] = landscape
            self._save('start', self.first_step, self.start)

    # ------------------------------------------------------------ time

    def _timed(self, work, *args):
        began = self.clock()
        try:
            return work(*args)
        finally:
            self.spent += self.clock() - began

    def _allowed(self):
        """Seconds the run has earned for looking and not used yet."""
        if not (self.start.get('map') or {}).get('steps'):
            return self._earned() - self.spent
        return self._earned() * 2 / 3 - (self.spent - self.maps)  # the maps have a third to themselves

    def _whole(self):
        """Seconds this training should take in all, going by its steps so far."""
        return (self.clock() - self.began) / max(1, self.made) * (self.run.total_steps - self.from_step)

    def _share(self):
        return max(self.share, min(0.3, 3 * self.share, SHORT / max(1e-9, self._whole())))

    def _earned(self):
        return self._share() * (self.clock() - self.began)

    def _trend_fits(self):
        """A third of the time is the trend's, so that watching often never eats up the looks."""
        return self.trends + self.trend_cost <= self._earned() / 3

    def _due(self, last, step, rows):
        return last is None or step - last >= max(1, self.run.total_steps // rows)

    # ------------------------------------------------------------ the layers

    def _norms(self, tensors_of):
        """One number per layer, with a single read from the GPU for all of them."""
        import torch
        out = []
        for ps in self.layers:
            found = [t for t in map(tensors_of, ps) if t is not None]
            out.append(torch.stack([t.detach().float().norm() for t in found]).norm() if found else None)
        have = [o for o in out if o is not None]
        got = iter(torch.stack(have).tolist() if have else [])
        return [None if o is None else next(got) for o in out]

    def gradients(self, step):
        """Call after the backward pass and before the gradients are clipped."""
        every = max(1, self.run.total_steps // LAYER_ROWS)
        self.wanted = self.on and (step % every == 0 or step == self.from_step + 1)
        self.pulled = self._safely(self._timed, self._norms, lambda p: p.grad) if self.wanted else None

    def moved(self, step, optimizer):
        """Call after the optimizer's step. Its size is worked out from AdamW's own memory, so no copy is kept."""
        if self.wanted and self.pulled is not None:
            self._safely(self._timed, self._layers, step, optimizer)

    def _layers(self, step, optimizer):
        group_of = {id(p): g for g in optimizer.param_groups for p in g['params']}

        def move(p):
            state, group = optimizer.state.get(p), group_of.get(id(p))
            if not state or 'exp_avg' not in state or group is None:
                return None
            count, (b1, b2) = float(state['step']), group['betas']
            size = (state['exp_avg_sq'] / (1 - b2 ** count)).sqrt() + group['eps']
            return group['lr'] * state['exp_avg'] / (1 - b1 ** count) / size

        weight, went = self._norms(lambda p: p), self._norms(move)
        self._save('layers', step, {'gradient': self.pulled, 'weight': weight,
                                    'update': [None if m is None or not w else m / w for m, w in zip(went, weight, strict=True)]})

    # ------------------------------------------------------------ after a step

    def after(self, step):
        """Call between two steps. Looks only when the run has earned the time for it."""
        if not self.on:
            return
        self.made = step - self.from_step
        if self._due(self.trended, step, TREND_ROWS) and (self._trend_fits() or step == self.run.total_steps):
            self._safely(self._timed, self._trend, step)
        if self.on and self.map_steps is None and (self.made >= 3 or step == self.run.total_steps):
            self._safely(self._plan_map, step)
        if self.on and self.map_steps and step >= self.map_steps[0]:
            self._safely(self._timed, self._map, step)
        if not self.on or not self.landscape or not self._due(self.looked, step, LOOK_ROWS):
            return
        points = self._points(step)
        if points:
            self._safely(self._timed, self._try_look, step, points)

    def _points(self, step):
        """How fine the next sheet may be, or 0 to wait."""
        room, finest = min(LONGEST, self._allowed()), MOST
        if self.looked is None:  # a coarse one soon, once the model has moved a little
            if self.made < 3 and step < self.run.total_steps:
                return 0
            room, finest = max(room, min(FIRST, FIRST_SHARE * self._whole())), 7
        # The points, the line down the gradient, two gradients and the few tries that find how far to look.
        fits = [n for n in range(FEWEST, finest + 1, 2) if self.cost * (n * n + n + (26 if self.looked is None else 14)) <= room]
        return max(fits, default=0)

    def _trend(self, step):
        import torch
        began = self.clock()
        row = {'step': step}
        with torch.no_grad():
            for key, groups, order in (('train', self.train_groups, self.train_order), ('held', self.held_groups, self.held_order)):
                values = [v for g in groups for v in losses(self.model, g).tolist()]
                row[key] = [v for _, v in sorted(zip(order, values, strict=True))]
        self.trend_cost = self.clock() - began
        self.trends += self.trend_cost
        self.cost = max(1e-5, self.trend_cost / max(1, len(self.train_groups) + len(self.held_groups)))
        self.trended = step
        self.history = [r for r in self.history if r['step'] < step] + [row]
        self._save('trend', step, {'train': row['train'], 'held': row['held'], 'verdict': verdict(self.history)})

    # ------------------------------------------------------------ the map of the examples

    def _plan_map(self, step):
        """Choose the examples and the steps once, so that every map of the run shows the same ones."""
        self.map_steps = []
        try:
            self._choose_map(step)
        except Exception:
            self._map_failed()
            raise

    def _choose_map(self, step):
        samples, held_out = self.examples
        watched = max(1, len(self.train_order) + len(self.held_order))
        per_example = self.cost * (len(self.train_groups) + len(self.held_groups)) / watched
        purse = max(self._share() * self._whole() / 3, min(FIRST, FIRST_SHARE * self._whole()) / 2)
        available = len(samples) + len(held_out)
        count, maps = example_map.plan(available, per_example, purse)
        if not count:
            return self._say_map({'state': 'few' if available < example_map.FEWEST else 'short', 'examples': [], 'held': 0, 'steps': []})
        held = min(len(held_out), max(count // 4, count - len(samples)))
        chosen = [*spread(samples, count - held), *(spread(held_out, held) if held else [])]
        left, total = self.run.total_steps - step, self.run.total_steps
        steps = sorted({step + left * k // (maps - 1) for k in range(maps)}) if maps > 1 else [total]
        self.mapped, self.map_steps, self.places = chosen, steps, None
        self._say_map({'state': 'waiting', 'examples': [s['sample_id'] for s in chosen], 'held': held, 'steps': steps})

    def _take_up_map(self, known):
        """After a break, go on with the examples and the steps that were chosen before it."""
        by_id = {s['sample_id']: s for rows in self.examples for s in rows}
        self.start['map'], self.places = known, None
        self.map_steps = [s for s in known['steps'] if s > self.from_step]
        self.mapped = [by_id[i] for i in known['examples'] if i in by_id]
        if len(self.mapped) != len(known['examples']) or known['state'] == 'failed':
            self.map_steps = []

    def _say_map(self, said):
        self.start['map'] = said
        self._save('start', self.first_step, self.start)

    def _map_failed(self):
        """No more maps. Say so, unless there is one to show or another reason was given."""
        self.map_steps, known = [], self.start.get('map')
        if known is None or known['state'] == 'waiting':
            self._say_map({**(known or {'examples': [], 'held': 0, 'steps': []}), 'state': 'failed'})

    def _map(self, step):
        import torch
        began = asked = self.clock()
        self.map_steps = [s for s in self.map_steps if s > step]
        try:
            groups, order = _groups(self.mapped, self.device)
            errors, wrong, seen = [], [], []
            with torch.no_grad():
                for group in groups:
                    for rows, found in zip((errors, wrong, seen), example_map.read(self.model, group), strict=True):
                        rows.extend(found)
                    if self.clock() - asked > SAY_EVERY:
                        asked = self.clock()
                        if not self.alive():
                            return
                back = sorted(range(len(order)), key=order.__getitem__)
                errors, wrong = [errors[k] for k in back], [wrong[k] for k in back]
                drawn, self.places = example_map.draw(torch.stack([seen[k] for k in back]), wrong, self.places)
            self._save('map', step, {**drawn, 'error': errors, 'wrong': wrong})
            if self.start['map']['state'] != 'measured':
                self._say_map({**self.start['map'], 'state': 'measured'})
        except Exception:
            self._map_failed()
            raise
        finally:
            self.maps += self.clock() - began

    # ------------------------------------------------------------ the sheet

    def _copy(self):
        return [p.detach().to('cpu', copy=True) for p in self.weights]

    def _room(self):
        """Whether copies of the trained weights fit beside the training."""
        import torch
        need, kind = 5 * self.bytes, self.device.type
        if kind != 'cpu':
            getattr(torch, kind).empty_cache()
        if kind == 'cpu':
            return need <= HOST_ROOM
        if kind == 'mps':
            from modelanvil.runners.training.hf_runtime import mps_memory
            return need + SPARE <= mps_memory()['process_headroom_bytes']
        return need + SPARE <= getattr(torch, kind).mem_get_info(self.device)[0]

    def _try_look(self, step, points):
        import torch
        self.looked = step
        if not self._room():
            return self._say('no_room')
        if self.before is None:  # there was no room until now, and a look needs a place the model came from
            self.before, self.before_step = self._copy(), step
            return self._say('waiting')
        try:
            self._look(step, points)
            self._say('measured')
        except _Stop:
            pass
        except WeightsMoved:
            raise
        except Exception:
            self.landscape = False
            self._say('failed')
            raise
        finally:
            if self.device.type != 'cpu':
                getattr(torch, self.device.type).empty_cache()

    @contextlib.contextmanager
    def _put_back(self):
        """The weights as they are now, and as they will be again whatever happens in between."""
        import torch
        home = [p.detach().clone() for p in self.weights]
        try:
            yield home
        finally:
            try:
                with torch.no_grad():
                    for p, h in zip(self.weights, home, strict=True):
                        p.copy_(h)
                    same = all(torch.equal(p, h) for p, h in zip(self.weights, home, strict=True))
            except Exception as error:
                raise WeightsMoved('The weights could not be restored after a look inside the model.') from error
            if not same:
                raise WeightsMoved('The weights changed during a look inside the model.')

    def _gradient(self, group):
        import torch
        with torch.enable_grad():
            got = torch.autograd.grad(losses(self.model, group).mean(), self.weights, allow_unused=True)
        return [torch.zeros_like(p) if g is None else g.detach() for g, p in zip(got, self.weights, strict=True)]

    def _look(self, step, n):
        import torch
        own_heights = self.high is self.pull
        with self._put_back() as home, torch.no_grad():
            size = _dot(home, home) ** 0.5
            slope = self._gradient(self.pull)
            steep = _dot(slope, slope) ** 0.5
            if not steep > 0 or not math.isfinite(steep):
                raise _Stop
            other = slope if own_heights else self._gradient(self.high)
            promised = _dot(slope, other) / steep  # how fast the heights' own error falls this way, close by
            agree = promised / max(_dot(other, other) ** 0.5, 1e-30)
            del other
            down = [g / -steep for g in slope]
            del slope
            side = [h - b.to(h) for h, b in zip(home, self.before, strict=True)]
            went = _dot(side, side) ** 0.5
            along = _dot(side, down)
            if not went > 0:
                raise _Stop
            side = [s - along * d for s, d in zip(side, down, strict=True)]
            wide = _dot(side, side) ** 0.5
            side = [s / max(wide, 1e-30) for s in side]  # across the way down, so that the two make a flat sheet
            start = {}

            def at(group, a, b=0.0):
                """The error of every example there, less what it is here."""
                for p, h, d, s in zip(self.weights, home, down, side, strict=True):
                    p.copy_(h).add_(d, alpha=float(a))
                    if b:
                        p.add_(s, alpha=float(b))
                return [x - y for x, y in zip(losses(self.model, group).tolist(), start[id(group)], strict=True)]

            for group in {id(g): g for g in (self.pull, self.high)}.values():
                start[id(group)] = losses(self.model, group).tolist()
            pull, high = statistics.fmean(start[id(self.pull)]), statistics.fmean(start[id(self.high)])
            # As far as the other side of the valley: where the error on the way down is as high as here again.
            lower = lambda x: statistics.fmean(at(self.pull, x)) < 0
            far = self.far / 1.7 if self.far else 1e-3 * size
            factor = 1.7 if lower(far) else 1 / 1.7
            for _ in range(10):
                far *= factor
                if lower(far) != (factor > 1):
                    break
            if factor < 1:
                far *= 1.7
            self.far = far
            # Is the gradient right? A small step to both sides, on both groups.
            tiny = 0.02 * far
            falls = lambda g: (statistics.fmean(at(g, -tiny)) - statistics.fmean(at(g, tiny))) / (2 * tiny)
            checked = {'step': tiny, 'trained': falls(self.pull), 'heights': None if own_heights else falls(self.high)}
            line = [far * (2 * k / (n - 1) - 1) for k in range(n)]
            middle = n // 2
            z, err = [None] * (n * n), [None] * (n * n)
            own = [pull + statistics.fmean(at(self.pull, x)) if k != middle else pull for k, x in enumerate(line)]
            todo = sorted(((i, j) for i in range(n) for j in range(n)), key=lambda c: (c[0] - middle) ** 2 + (c[1] - middle) ** 2)
            payload = {'n': n, 'far': far, 'z': z, 'err': err, 'here': high, 'own_here': pull, 'own': own, 'steep': steep,
                       'promised': promised, 'agree': None if own_heights else agree, 'checked': checked,
                       'went': went, 'went_down': along / went, 'went_since': self.before_step,
                       'took': self.spent / max(1e-9, self.clock() - self.began),
                       'heights': 'trained' if own_heights else 'held_out', 'examples': len(start[id(self.high)])}
            said = self.clock()
            for k, (i, j) in enumerate(todo):
                gaps = at(self.high, line[j], line[i])
                z[i * n + j] = high + statistics.fmean(gaps)
                err[i * n + j] = paired(gaps, [0.0] * len(gaps))[1]
                if k + 1 < len(todo) and self.clock() - said > SAY_EVERY:
                    said = self.clock()
                    self._save('look', step, {**payload, 'done': False})
                    if not self.alive():
                        raise _Stop
            self._save('look', step, {**payload, 'done': True})
            self.before, self.before_step = [h.to('cpu', copy=True) for h in home], step
