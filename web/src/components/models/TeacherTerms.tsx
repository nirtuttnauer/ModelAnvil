import { ExternalLink } from 'lucide-react';
import { Badge } from '../ui';
import type { ModelTerms } from '../../api/model-spec';
import { getLocale, t } from '../../i18n';
import './teacher-terms.css';

/** The three short answers a person can compare at a glance. A model nobody reviewed is never shown as free of limits. */
export function termsState(terms?: ModelTerms): 'unknown' | 'changed' | 'limits' | 'clear' {
  if (!terms?.reviewed) return terms?.changed ? 'changed' : 'unknown';
  return terms.limits_training === 'yes' ? 'limits' : terms.limits_training === 'no' ? 'clear' : 'unknown';
}

export function TermsLabel({ terms }: { terms?: ModelTerms }) {
  const state = termsState(terms);
  return <Badge tone={state === 'clear' ? 'success' : 'caution'}>{t(`terms.short.${state}`)}</Badge>;
}

/** What is known about one teacher's terms, with the pages it was read on. */
export function TeacherTerms({ terms, provider, here }: { terms?: ModelTerms; provider?: string; /** The model runs on the computer that builds. */ here?: boolean }) {
  const state = termsState(terms);
  const limits = terms?.limits_training ?? 'unknown', learns = terms?.learns_from_prompts ?? 'unknown';
  return <div className="teacher-terms">
    <p><TermsLabel terms={terms} /></p>
    {(state === 'unknown' || state === 'changed') && <p>{t(`terms.${state}`)}</p>}
    <ul>
      <li>{terms?.license ? t(terms.declared ? 'terms.license.declared' : 'terms.license', { license: terms.license }) : t('terms.license.unknown')}</li>
      {!here && <li>{t(`terms.learns.${learns}`, { provider: provider ?? '' })}</li>}
      <li>{t(`terms.limits.${limits}`, { provider: provider ?? '' })}</li>
    </ul>
    {(terms?.link || terms?.license_link) && <p className="teacher-terms-links">
      {terms.link && terms.link !== terms.license_link && <TermsLink href={terms.link}>{t('terms.read')}</TermsLink>}
      {terms.license_link && <TermsLink href={terms.license_link}>{t(terms.license ? 'terms.readLicense' : 'terms.readPage')}</TermsLink>}
      {terms.checked_on && <span className="muted">{t('terms.checked', { date: new Date(`${terms.checked_on}T12:00:00`).toLocaleDateString(getLocale(), { dateStyle: 'medium' }) })}</span>}
    </p>}
  </div>;
}

function TermsLink({ href, children }: { href: string; children: string }) {
  return <a href={href} target="_blank" rel="noreferrer">{children}<ExternalLink size={14} aria-hidden="true" /></a>;
}
