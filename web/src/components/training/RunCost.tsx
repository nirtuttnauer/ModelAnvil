import { useState } from 'react';
import { Coins } from 'lucide-react';
import { errorMessage } from '../../api/client';
import { trainingDuration } from '../../api/training-progress';
import { formatMoney, formatRate, priceProblem, setComputePrice, type RunEconomics } from '../../api/training-costs';
import { Button, Notice, Select, Stat, StatRow, TextControl } from '../ui';
import { t } from '../../i18n';

const CURRENCIES = ['USD', 'EUR', 'GBP', 'ILS', 'JPY', 'INR'];

/** Wall-clock time, engine time, throughput and cost of one run, with an inline price for its worker pool. */
export function RunCost({ economics, pool, token }: { economics: RunEconomics; pool: number | null; token: string }) {
  const [value, setValue] = useState<RunEconomics>(economics);
  const [price, setPrice] = useState(''), [currency, setCurrency] = useState('USD');
  const [busy, setBusy] = useState(false), [error, setError] = useState(''), [touched, setTouched] = useState(false);
  const problem = priceProblem(price, currency);
  async function save() {
    setTouched(true);
    if (problem || pool == null) return;
    setBusy(true); setError('');
    try {
      const saved = await setComputePrice(token, pool, price, currency);
      // A pool's first price also covers earlier runs, so this run can be costed right away.
      setValue(current => ({ ...current, price: saved.price, currency: saved.price.currency, cost_note: '',
        cost: current.wall_seconds == null ? null : current.wall_seconds / 3600 * saved.price.price_per_hour }));
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const askPrice = !value.price && pool != null && value.cost_note.startsWith('Set a price');
  return <section className="run-cost" aria-labelledby="run-cost-title">
    <h3 id="run-cost-title"><Coins size={16} aria-hidden="true" />{t('train.cost.title')}</h3>
    <StatRow>
      <Stat label={value.running ? t('train.cost.wallSoFar') : t('train.cost.wall')} value={trainingDuration(value.wall_seconds)}
        hint={value.seconds_per_step ? t('train.cost.perStep', { seconds: value.seconds_per_step < 1 ? value.seconds_per_step.toFixed(2) : value.seconds_per_step.toPrecision(3) }) : undefined} />
      <Stat label={t('train.cost.engine')} value={trainingDuration(value.engine_seconds)} hint={t('train.cost.engineHint')} />
      <Stat label={t('train.cost.throughput')} value={formatRate(value.tokens_per_second)} hint={t('train.cost.throughputHint')} />
      <Stat label={value.running ? t('train.cost.costSoFar') : t('train.cost.cost')} value={value.price ? formatMoney(value.cost, value.currency) : t('train.cost.notPriced')}
        hint={value.price ? t('train.cost.perHour', { price: formatMoney(value.price.price_per_hour, value.currency) }) : undefined} />
    </StatRow>
    {!askPrice && value.cost_note && <p className="muted">{value.cost_note}</p>}
    {askPrice && <div className="run-cost-price">
      <TextControl label={t('train.cost.priceLabel')} type="number" min="0" max="10000" step="0.01" inputMode="decimal" placeholder="1.20"
        value={price} disabled={busy} error={touched && problem ? problem : undefined}
        hint={t('train.cost.priceHint')} onChange={event => setPrice(event.target.value)} />
      <Select label={t('train.cost.currency')} value={currency} disabled={busy} onChange={event => setCurrency(event.target.value)} options={CURRENCIES.map(code => ({ value: code, label: code }))} />
      <Button type="button" disabled={busy} onClick={() => void save()}>{busy ? t('common.saving') : t('train.cost.save')}</Button>
    </div>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
  </section>;
}
