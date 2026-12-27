import { Button, Disclosure, KeyValueList, RecordTable, Section, Select, TextControl } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { InspectorPanel } from '../components/shared/InspectorPanel';
import { useDraft } from '../components/shared/Draft';
import { BudgetLedger } from '../components/operations/BudgetLedger';
import { DataInspector } from '../components/shared/DataInspector';
import { useState, useEffect } from 'react';
import { apiRequest, errorMessage } from '../api/client';
import { ResourceState } from '../components/shared/ResourceState';
import { ChartPanel, ChartEmpty, BarChart } from '../components/shared/Charts';
import { BudgetPolicyEditor } from '../components/operations/BudgetPolicyEditor';
import { t, tp } from '../i18n';
import './styles/operations.css';

export interface UsageSummaryItem {
  unit: string;
  total_quantity: string;
  total_amount: string | null;
  priced_event_count?: number;
  unpriced_event_count?: number;
  event_count: number;
  currency: string;
}

export interface UsageSummaryResponse {
  tenant_id: string;
  usage_by_unit: UsageSummaryItem[];
  total_policies: number;
  active_reservations_count: number;
  total_reserved_amount: string | null;
  reserved_by_unit?: { unit: string; currency: string; reserved_amount: string; reservation_count: number }[];
}

export interface BudgetsPageProps {
  token: string;
  refreshKey?: number;
}

export function BudgetsPage({ token, refreshKey = 0 }: BudgetsPageProps) {
  const filters = useDraft('budget-filters', { scope: 'project', dateFrom: '', dateTo: '', unit: '', currency: 'all' });
  const [scope, setScope] = filters.field('scope'), [dateFrom, setDateFrom] = filters.field('dateFrom'), [dateTo, setDateTo] = filters.field('dateTo');
  const [unit, setUnit] = filters.field('unit'), [currency, setCurrency] = filters.field('currency');
  const params = new URLSearchParams({ scope });
  if (dateFrom) params.set('date_from', dateFrom); if (dateTo) params.set('date_to', dateTo);
  if (unit) params.set('unit', unit); if (currency !== 'all') params.set('currency', currency);
  const ledgerQuery = '?' + params.toString();
  const [summary, setSummary] = useState<UsageSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [selected, setSelected] = useState<UsageSummaryItem | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true); setError(null); setSummary(null); setSelected(null);
    apiRequest<UsageSummaryResponse>('/api/v1/usage-events/summary/'+ledgerQuery, token, { signal: controller.signal })
      .then(data => { if (!controller.signal.aborted) setSummary(data); })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [token, refreshKey, retry, ledgerQuery]);
  const currencies = [...new Set(summary?.usage_by_unit.map(u => u.currency) || [])];
  const rows = summary?.usage_by_unit ?? [];
  const reserved = summary?.reserved_by_unit?.length ? summary.reserved_by_unit.map(row => `${row.reserved_amount} ${row.unit}${row.currency ? ` · ${row.currency}` : ''}`).join(' / ') : summary?.total_reserved_amount ?? t('budget.none');

  return <div className="ops-page">
    <BudgetPolicyEditor token={token} refreshKey={refreshKey + retry} onChanged={() => setRetry(v => v + 1)} />
    <Section title={t('budget.usage')} description={t('budget.usageHint')} actions={<Button type="button" variant="quiet" disabled={loading} onClick={() => setRetry(v => v + 1)}>{t('budget.refresh')}</Button>}>
      <Disclosure summary={t('common.filters')} variant="quiet"><div data-ui="field-grid">
        <Select label={t('budget.scope')} value={scope} onChange={e => setScope(e.target.value)} options={[{ value: 'project', label: t('budget.scopeProject') }, { value: 'tenant', label: t('budget.scopeTenant') }]} />
        <TextControl label={t('budget.unit')} value={unit} onChange={e => setUnit(e.target.value)} placeholder={t('budget.allUnits')} />
        <TextControl label={t('budget.from')} type="date" value={dateFrom} onChange={e => setDateFrom(e.target.value)} />
        <TextControl label={t('budget.through')} type="date" value={dateTo} onChange={e => setDateTo(e.target.value)} />
        <Select label={t('common.currency')} value={currency} onChange={e => setCurrency(e.target.value)} options={[{ value: 'all', label: t('budget.allCurrencies') }, { value: '', label: t('budget.unpricedCurrency') }, { value: 'USD', label: 'USD' }, { value: 'EUR', label: 'EUR' }]} />
      </div></Disclosure>
      <ResourceState loading={loading} error={error} onRetry={() => setRetry(v => v + 1)} />
      {summary && <p className="ops-count">{tp('budget.activeReservations', summary.active_reservations_count)} · {t('budget.reservedSummary', { amount: reserved })} · {tp('budget.policyCount', summary.total_policies)}</p>}
      <div data-ui="split" data-open={selected ? '' : undefined}>
        <div className="ops-main">
          {!loading && !error && !rows.length && <EmptyState kind="budgets" title={t('budget.emptyUsage')} description={t('budget.emptyUsageHint')} />}
          {rows.length > 0 && <div className="table-scroll" tabIndex={0}><RecordTable>
            <thead><tr><th>{t('budget.unit')}</th><th>{t('budget.totalQuantity')}</th><th>{t('budget.recordedCost')}</th><th>{t('budget.events')}</th></tr></thead>
            <tbody>{rows.map(u => <tr key={`${u.unit}-${u.currency}`} aria-selected={selected === u || undefined}>
              <td><Button type="button" variant="quiet" size="sm" onClick={() => setSelected(u)}>{u.unit}</Button></td>
              <td>{u.total_quantity}</td>
              <td>{u.total_amount ?? t('budget.unpriced')} {u.currency}{!!u.unpriced_event_count && <small>{t('budget.unpricedEvents', { n: String(u.unpriced_event_count) })}</small>}</td>
              <td>{u.event_count}</td>
            </tr>)}</tbody>
          </RecordTable></div>}
        </div>
        {selected && <InspectorPanel key={`${selected.unit}-${selected.currency}`} eyebrow={t('budget.unit')} title={selected.unit} closeLabel={t('budget.closeDetails')} onClose={() => setSelected(null)}>
          <KeyValueList items={[
            { label: t('budget.totalQuantity'), value: selected.total_quantity },
            { label: t('budget.recordedAmount'), value: selected.total_amount ?? t('budget.unpriced') },
            { label: t('common.currency'), value: selected.currency || t('common.notReported') },
            { label: t('budget.usageEvents'), value: selected.event_count },
            { label: t('budget.unpricedEventsLabel'), value: selected.unpriced_event_count ?? 0 },
          ]} />
          <Disclosure summary={t('common.exactValues')} variant="quiet"><DataInspector value={selected} /></Disclosure>
          <p className="ops-footnote">{t('budget.separateCurrencies')}</p>
        </InspectorPanel>}
      </div>
    </Section>
    <BudgetLedger token={token} query={ledgerQuery} refreshKey={refreshKey + retry} />
    <Disclosure summary={t('common.insights')} variant="card"><div className="ops-charts">
      {currencies.length ? currencies.map(currency => <ChartPanel key={currency} title={t('budget.costsIn', { currency: currency || t('budget.unspecifiedCurrency') })} description={t('budget.costsHint')}><BarChart data={summary!.usage_by_unit.filter(u => u.currency === currency && u.total_amount !== null && u.total_amount.trim() !== '' && Number.isFinite(Number(u.total_amount))).map(u => ({ label: u.unit, value: Number(u.total_amount), detail: t('budget.barDetail', { quantity: u.total_quantity, events: String(u.event_count) }), color: 0 }))} unit={currency || t('budget.currencyNotReported')} emptyMessage={t('budget.noNumericCost')} /></ChartPanel>) : <ChartPanel title={t('budget.resourceCosts')} description={t('budget.resourceCostsHint')}><ChartEmpty message={t('budget.needEvents')} /></ChartPanel>}
      <ChartPanel title={t('budget.reservations')} description={t('budget.reservationsHint')}><KeyValueList items={[
        { label: t('budget.reservedPending'), value: reserved },
        { label: t('budget.activeReservationsLabel'), value: summary?.active_reservations_count ?? t('common.notLoaded') },
        { label: t('budget.policies'), value: summary?.total_policies ?? t('common.notLoaded') },
      ]} /></ChartPanel>
    </div></Disclosure>
  </div>;
}
