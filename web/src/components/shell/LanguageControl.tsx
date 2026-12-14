import { Languages } from 'lucide-react';
import { LOCALES, setLocale, t, useLocale, isLocale } from '../../i18n';

/** Language picker. Names are shown in their own language so anyone can find theirs. */
export function LanguageControl({ className = 'theme-control' }: { className?: string }) {
  const locale = useLocale();
  return <label className={className}><Languages size={16} aria-hidden="true" /><span>{t('language.label')}</span>
    <select aria-label={t('language.label')} value={locale} onChange={event => { if (isLocale(event.target.value)) setLocale(event.target.value); }}>
      {LOCALES.map(item => <option key={item.code} value={item.code} lang={item.code}>{item.name}</option>)}
    </select>
  </label>;
}
