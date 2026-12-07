import { apiRequest } from './client.ts';

export interface ComputePrice { price_per_hour: number; currency: string; effective_from: string; revision: string }
export interface RunEconomics {
  running: boolean; wall_seconds: number | null; engine_seconds: number | null; training_pairs: number | null; tokens_per_second: number | null;
  seconds_per_step: number | null; price: ComputePrice | null; cost: number | null; currency: string | null; cost_note: string;
}

export function formatMoney(value: number | null | undefined, currency: string | null | undefined): string {
  if (value == null || !Number.isFinite(value) || !currency) return 'Unknown';
  const digits = value > 0 && value < 0.1 ? 3 : 2;
  try { return new Intl.NumberFormat(undefined, { style: 'currency', currency, minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value); }
  catch { return `${value.toFixed(digits)} ${currency}`; }
}

export function formatRate(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return 'Not measured';
  return `${value >= 100 ? Math.round(value).toLocaleString() : value.toPrecision(3)} tokens/s`;
}

/** Cost of the remaining steps at the run's own pace and price, added to what it has cost so far. */
export function projectedCost(economics: RunEconomics | null | undefined, remainingSeconds: number | null): number | null {
  if (!economics?.price || economics.cost == null || remainingSeconds == null || !Number.isFinite(remainingSeconds)) return null;
  return economics.cost + remainingSeconds / 3600 * economics.price.price_per_hour;
}

export function priceProblem(value: string, currency: string): string {
  const price = Number(value);
  if (value.trim() === '' || !Number.isFinite(price)) return 'Enter the price per hour.';
  if (price < 0 || price > 10000) return 'Use a price between 0 and 10,000.';
  if (!/^[A-Za-z]{3}$/.test(currency)) return 'Use a three-letter currency code.';
  return '';
}

export function setComputePrice(token: string, pool: number, price: string, currency: string) {
  return apiRequest<{ pool: number; pool_name: string; price: ComputePrice }>('/api/v1/compute-prices/', token,
    { method: 'POST', body: JSON.stringify({ pool, price_per_hour: price, currency: currency.toUpperCase() }) });
}
