import { formatFullTime, formatWhen } from '../../api/time';
import { t, useLocale } from '../../i18n';

/** A short timestamp ("Today, 9:58 AM") with the full date and time on hover and in the machine-readable attribute. */
export function When({ value }: { value: string | number | Date }) {
  const locale = useLocale();
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return <span>{t('common.unknownTime')}</span>;
  return <time data-ui="when" dateTime={date.toISOString()} title={formatFullTime(date, locale)}>{formatWhen(date, Date.now(), locale)}</time>;
}
