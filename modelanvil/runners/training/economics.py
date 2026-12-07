"""Training time and cost: an hourly compute price per worker pool, applied to wall-clock time.

Prices are append-only ``RateRevision`` records (resource kind ``training_compute``, unit
``hour``, provider ``worker-pool:<id>``), so a run is always costed at the price in effect
when it started. A pool's first price also covers its earlier runs; changing it later never
rewrites past runs.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone as dt_timezone
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation

from django.utils import timezone

from modelanvil.core.ids import uuid7

KIND, UNIT = 'training_compute', 'hour'
MAX_PRICE = Decimal('10000')
FIRST_PRICE_FROM = datetime(2000, 1, 1, tzinfo=dt_timezone.utc)


def provider(pool_id) -> str:
    return f'worker-pool:{pool_id}'


def current_price(tenant, pool_id, at=None):
    from django.db.models import Q
    from modelanvil.budgets.models import RateRevision
    if pool_id is None:
        return None
    at = at or timezone.now()
    return (RateRevision.all_objects.filter(tenant_id=tenant, resource_kind=KIND, unit=UNIT, provider=provider(pool_id), effective_from__lte=at)
            .filter(Q(effective_until__isnull=True) | Q(effective_until__gt=at)).order_by('-effective_from', '-id').first())


def parse_price(value, currency):
    try:
        price = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError('Enter the price per hour as a number.') from None
    if not price.is_finite() or price < 0 or price > MAX_PRICE:
        raise ValueError('The price per hour must be between 0 and 10,000.')
    if not isinstance(currency, str) or len(currency) != 3 or not currency.isalpha():
        raise ValueError('Use a three-letter currency code such as USD.')
    return price.quantize(Decimal('0.000001')), currency.upper()


def set_price(*, tenant, pool_id, price, currency, actor):
    from modelanvil.budgets.models import RateRevision
    price, currency = parse_price(price, currency)
    # A pool's first price also covers its earlier runs; later changes apply from now on.
    first = not RateRevision.all_objects.filter(tenant_id=tenant, resource_kind=KIND, unit=UNIT, provider=provider(pool_id)).exists()
    start = FIRST_PRICE_FROM if first else timezone.now()
    return RateRevision.objects.create(tenant_id=tenant, revision=f'compute:{pool_id}:{uuid7()}', provider=provider(pool_id),
        resource_kind=KIND, unit=UNIT, unit_price=price, currency=currency, effective_from=start,
        source=f'Set in ModelAnvil by user {actor}')


def price_json(rate):
    return None if rate is None else {'price_per_hour': float(rate.unit_price), 'currency': rate.currency,
                                      'effective_from': rate.effective_from.isoformat(), 'revision': rate.revision}


def money(value: Decimal) -> float:
    return float(value.quantize(Decimal('0.0001'), rounding=ROUND_HALF_EVEN))


def run_economics(run, now=None):
    """Wall-clock and engine time, throughput and cost for one run (so far, while it is running)."""
    now = now or timezone.now()
    metrics = [m for m in (run.metrics_log or []) if isinstance(m, dict)]
    engine = sum(m.get('engine_wall_seconds') or 0 for m in metrics if isinstance(m.get('engine_wall_seconds'), (int, float)))
    pairs = sum(m.get('training_pairs') or 0 for m in metrics if isinstance(m.get('training_pairs'), (int, float)))
    started = run.started_at
    finished = run.completed_at if run.status in ('completed', 'failed', 'cancelled') else None
    wall = max(0.0, ((finished or now) - started).total_seconds()) if started else None
    value = {'running': started is not None and finished is None, 'wall_seconds': wall, 'engine_seconds': engine or None,
             'training_pairs': pairs or None, 'tokens_per_second': pairs / engine if engine else None,
             'seconds_per_step': wall / run.current_step if wall and run.current_step else None,
             'price': None, 'cost': None, 'currency': None, 'cost_note': ''}
    simulation = (run.hardware_config or {}).get('execution_mode') == 'simulation'
    if simulation:
        value['cost_note'] = 'Synthetic runs use no compute.'
        return value
    rate = current_price(run.tenant_id, run.pool_id, at=started) if started else None
    if rate is None:
        value['cost_note'] = 'Set a price per hour for this worker pool to see cost.' if run.pool_id else 'No worker pool, so no compute price applies.'
        return value
    value.update(price=price_json(rate), currency=rate.currency)
    if wall is not None:
        value['cost'] = money(Decimal(str(wall)) / Decimal(3600) * rate.unit_price)
    return value


def similar_run_estimate(pins, *, tenant, project, pool):
    """Wall seconds per next-token pair from the latest completed run with the same runtime, model, recipe and device."""
    from modelanvil.identity.models import get_accessible_queryset
    from modelanvil.runners.models import TrainingRun
    runs = get_accessible_queryset(TrainingRun, tenant_id=tenant, project_id=project).filter(
        pool=pool, status='completed', started_at__isnull=False, completed_at__isnull=False).order_by('-completed_at')[:20]
    for run in runs:
        prior = (run.hardware_config or {}).get('pins', {})
        if any(prior.get(k) != pins.get(k) for k in ('runtime', 'base_digest', 'recipe', 'accelerator')):
            continue
        pairs = sum(m.get('training_pairs') or 0 for m in run.metrics_log or [] if isinstance(m, dict))
        wall = (run.completed_at - run.started_at).total_seconds()
        if pairs > 0 and wall > 0 and math.isfinite(wall):
            return {'run_id': str(run.run_id), 'seconds_per_pair': wall / pairs, 'wall_seconds': wall, 'training_pairs': pairs}
    return None


def estimated_cost(seconds, tenant, pool_id):
    rate = current_price(tenant, pool_id)
    if rate is None or seconds is None:
        return {'known': False, 'value': None, 'reason': 'Set a price per hour for this worker pool.'}, None
    return {'known': True, 'value': money(Decimal(str(seconds)) / Decimal(3600) * rate.unit_price), 'reason': ''}, rate.currency
