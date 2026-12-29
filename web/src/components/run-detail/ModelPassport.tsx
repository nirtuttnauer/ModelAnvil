import { useEffect, useState, type ChangeEvent } from 'react';
import { BadgeCheck, Building2, Copy, Database, Download, FileText, Gauge, GitBranch, Layers, ShieldAlert, ShieldCheck, Target, type LucideIcon } from 'lucide-react';
import { Badge, Button, Card, Checkbox, Disclosure, Field, FileInput, Notice, Section } from '../ui';
import { errorMessage } from '../../api/client';
import {
  changeListing, checkPassport, fetchPassportFile, getExchange, getPassport, headlineScore, lineageChain, passportFileName, renamed, saveBlob, shareModel,
  type ExchangeListing, type Passport, type PassportCheck,
} from '../../api/passport';
import { getLocale, t, tp, type MessageKey } from '../../i18n';
import { BlindTestAuthor, BlindTestOutcome, BlindTestScores } from '../models/BlindTestScores';
import { WrittenBy } from '../models/WrittenBy';
import './passport.css';

function number(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined) return '—';
  return value.toLocaleString(getLocale(), { maximumFractionDigits: digits });
}

function score(value: number | null): string {
  if (value === null) return '—';
  return value <= 1 && value >= 0 ? `${number(value * 100, 1)}%` : number(value, 3);
}

function Stamp({ icon: Icon, label, value, detail, tone, children }: { icon: LucideIcon; label: string; value: string; detail?: string; tone?: 'caution'; children?: React.ReactNode }) {
  return <li className="passport-stamp" data-tone={tone}>
    <span className="passport-stamp-icon" aria-hidden="true"><Icon size={16} /></span>
    <span className="passport-stamp-text">
      <span className="passport-stamp-label">{label}</span>
      <span className="passport-stamp-value">{value}</span>
      {detail && <span className="passport-stamp-detail">{detail}</span>}
      {children}
    </span>
  </li>;
}

/** The finished run's passport: the evidence at a glance, downloads, and a checker for passports from elsewhere. */
export function ModelPassport({ runId, token }: { runId: string; token: string }) {
  const [passport, setPassport] = useState<Passport | null>(null);
  const [error, setError] = useState('');
  const [examples, setExamples] = useState(false);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    setPassport(null); setError('');
    getPassport(runId, token, controller.signal).then(setPassport).catch((reason) => {
      if (!controller.signal.aborted) setError(errorMessage(reason));
    });
    return () => controller.abort();
  }, [runId, token]);

  async function download(format: 'json' | 'md') {
    if (!passport) return;
    setBusy(true); setError('');
    try { saveBlob(await fetchPassportFile(runId, token, format, examples), passportFileName(passport, format)); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  async function copyDigest() {
    if (!passport) return;
    try { await navigator.clipboard.writeText(passport.digest); setCopied(true); window.setTimeout(() => setCopied(false), 2000); }
    catch { setCopied(false); }
  }

  if (!passport) {
    return <Section title={t('passport.title')} className="passport" aria-busy={!error}>
      {error ? <Notice tone="error" role="alert">{error}</Notice> : <p className="muted">{t('passport.loading')}</p>}
    </Section>;
  }

  const evaluation = passport.evaluations[0];
  const tested = passport.build_test;
  const headline = evaluation ? headlineScore(evaluation) : null;
  const serving = passport.device_benchmarks.find(row => row.kind === 'inference' && row.value !== null);
  const training = passport.device_benchmarks.find(row => row.kind === 'training' && row.value !== null);
  const speed = serving ?? training;
  const data = passport.data;
  const chain = lineageChain(passport);
  const base = passport.base_model;

  return <Section collapsible title={t('passport.title')} description={t('passport.hint')} className="passport">
    <Card as="div" padded className="passport-card">
      <header className="passport-head">
        <span className="passport-seal" aria-hidden="true"><ShieldCheck size={22} /></span>
        <div className="passport-id">
          <h3><bdi>{passport.model.display_name || passport.model.name}</bdi> {!renamed(passport.model) && <span className="passport-version">r{passport.model.version}</span>}</h3>
          {renamed(passport.model) && <p className="muted">{t('passport.technicalName')} <code>{passport.model.name}</code> r{passport.model.version}</p>}
          <p className="passport-signed">
            <Badge tone="success"><BadgeCheck size={14} aria-hidden="true" />{t('passport.signedHere')}</Badge>
            <code title={passport.signature.public_key}>{t('passport.key', { key: passport.signature.key_id })}</code>
          </p>
        </div>
        <Button type="button" variant="quiet" size="sm" onClick={() => void copyDigest()} aria-live="polite">
          <Copy size={14} aria-hidden="true" />{copied ? t('passport.copied') : t('passport.copyDigest')}
        </Button>
      </header>

      <ul className="passport-stamps">
        <Stamp icon={Layers} label={t('passport.base')} value={base ? `${base.name} r${base.version}` : t('passport.scratch')}
          detail={base?.source_repo ?? (base?.parameters ? `${number(base.parameters / 1e6, 0)}M` : undefined)} />
        <Stamp icon={Database} label={t('passport.data')} value={data ? `${data.dataset} r${data.revision}` : t('passport.noData')}
          detail={data ? t('passport.dataDetail', { rows: number(data.rows, 0), sources: data.sources.length }) : undefined}
          tone={data && !data.licenses_declared ? 'caution' : undefined}>
          {data && (data.licenses_declared
            ? <span className="passport-stamp-detail">{t('passport.licenses', { licenses: data.licenses.join(', ') })}</span>
            : <span className="passport-stamp-warn"><ShieldAlert size={14} aria-hidden="true" />{t('passport.noLicense')}</span>)}
        </Stamp>
        <Stamp icon={Target} label={t('passport.eval')} value={headline ? score(headline.value) : tested ? score(tested.model.score) : t('passport.notEvaluated')}
          detail={headline && evaluation
            ? headline.baseline !== null
              ? t('passport.evalBaseline', { metric: t('passport.evalMetric', { metric: headline.key, suite: evaluation.suite ?? '' }), baseline: score(headline.baseline) })
              : t('passport.evalMetric', { metric: headline.key, suite: evaluation.suite ?? '' })
            : tested ? t('passport.testedByBuild', { cases: tested.cases, outcome: t(`build.verdict.${tested.outcome}` as MessageKey) }) : t('passport.evaluateIt')} />
        <Stamp icon={Gauge} label={t('passport.speed')}
          value={speed ? t(speed.unit === 'tokens_per_second' ? 'passport.tokensPerSecond' : 'passport.examplesPerSecond', { value: number(speed.value) }) : t('passport.noSpeed')}
          detail={speed ? t(speed.kind === 'inference' ? 'passport.servedOn' : 'passport.trainedOn', { device: speed.device }) : undefined} />
      </ul>

      {data && <WrittenBy sources={data.row_sources} id="passport" />}

      {tested && <section className="passport-test" aria-labelledby="passport-test-title">
        <h4 id="passport-test-title"><Target size={14} aria-hidden="true" />{t('passport.blindTest')}</h4>
        <BlindTestOutcome outcome={tested.outcome} />
        <BlindTestScores model={tested.model} base={tested.base} cases={tested.cases} />
        <BlindTestAuthor author={tested.test_author} counts={tested.test_authors} />
        <p className="muted">{t('build.how.instructions')}</p>
      </section>}

      <div className="passport-lineage">
        <h4><GitBranch size={14} aria-hidden="true" />{t('passport.lineage')}</h4>
        <p className="muted">{t('passport.lineageHint')}</p>
        <ol>
          {chain.map((step, index) => <li key={`${step.model_id ?? index}`} aria-current={index === chain.length - 1 ? 'true' : undefined}>
            <span className="passport-node">{step.model ?? '—'}</span>
            <small>{step.trained_by_run ? step.method.replace(/_/g, ' ') : step.method === 'imported' ? t('passport.imported') : step.method}{step.dataset ? ` · ${step.dataset}` : ''}</small>
          </li>)}
        </ol>
      </div>

      <p className="passport-failures muted">{passport.known_failures.length ? t('passport.failures', { count: passport.known_failures.length }) : t('passport.noFailures')}</p>

      <div className="passport-actions">
        <Button type="button" variant="primary" disabled={busy} onClick={() => void download('json')}><Download size={16} aria-hidden="true" />{t('passport.download')}</Button>
        <Button type="button" disabled={busy} onClick={() => void download('md')}><FileText size={16} aria-hidden="true" />{t('passport.downloadCard')}</Button>
        <Checkbox label={t('passport.examples')} hint={t('passport.examplesHint')} checked={examples} onChange={(event) => setExamples(event.target.checked)} />
      </div>
      {error && <Notice tone="error" role="alert">{error}</Notice>}
      <ShareWithOrganization runId={runId} modelId={passport.model.id} token={token} />
    </Card>
    <PassportChecker token={token} />
  </Section>;
}

/** Check a passport file: signature, digest, and whether this install issued it. */
export function PassportChecker({ token }: { token: string }) {
  const [result, setResult] = useState<PassportCheck | null>(null);
  const [error, setError] = useState('');

  async function choose(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    setResult(null); setError('');
    if (!file) return;
    let parsed: unknown;
    try { parsed = JSON.parse(await file.text()); }
    catch { setError(t('passport.checkUnreadable')); return; }
    try { setResult(await checkPassport(parsed, token)); }
    catch (reason) { setError(errorMessage(reason)); }
  }

  const model = result?.model ? `${result.model.name} r${result.model.version}` : '';
  return <Disclosure summary={t('passport.check')} variant="card" className="passport-check">
    <FileInput label={t('passport.checkFile')} hint={t('passport.checkHint')} accept=".json,application/json" onChange={(event) => void choose(event)} />
    <div aria-live="polite">
      {error && <Notice tone="error">{error}</Notice>}
      {result && (result.valid
        ? <Notice tone={result.issued_here ? 'success' : 'caution'}>{result.issued_here ? t('passport.checkHere', { model })
          : result.identity_replaced_at ? t('passport.checkEarlier', { model, when: new Date(result.identity_replaced_at).toLocaleDateString(getLocale(), { dateStyle: 'medium' }) })
          : t('passport.checkOther', { model, key: result.key_id ?? '' })}</Notice>
        : <Notice tone="error">{t('passport.checkBad', { reason: result.reason })}</Notice>)}
    </div>
  </Disclosure>;
}

/** Experimental: list this model in the organization's private exchange. Renders nothing when the exchange is off. */
export function ShareWithOrganization({ runId, modelId, token }: { runId: string; modelId: string; token: string }) {
  const [enabled, setEnabled] = useState(false);
  const [listing, setListing] = useState<ExchangeListing | null>(null);
  const [summary, setSummary] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    getExchange(token, controller.signal).then(state => {
      setEnabled(state.enabled);
      setListing(state.listings.find(item => item.mine && item.model.id === modelId) ?? null);
    }).catch(() => setEnabled(false));
    return () => controller.abort();
  }, [token, modelId]);

  async function share() {
    setBusy(true); setError('');
    try { setListing(await shareModel(runId, summary, token)); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  async function withdraw() {
    if (!listing) return;
    setBusy(true); setError('');
    try { await changeListing(listing.id, 'withdraw', token); setListing(null); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  if (!enabled) return null;
  return <div className="passport-share" data-shared={listing ? 'true' : undefined}>
    <span className="passport-share-icon" aria-hidden="true"><Building2 size={16} /></span>
    <div className="passport-share-body">
      <p className="passport-share-title">{listing ? t('exchange.sharedHere') : t('exchange.share')} <Badge tone="caution">{t('exchange.experimental')}</Badge></p>
      <p className="muted">{listing ? (listing.adoptions ? tp('exchange.reused', listing.adoptions) : t('exchange.notReused')) : t('exchange.shareHint')}</p>
      {!listing && <Field aria-label={t('exchange.summary')} placeholder={t('exchange.summary')} maxLength={280} value={summary} onChange={(event) => setSummary(event.target.value)} />}
      {error && <Notice tone="error" role="alert">{error}</Notice>}
    </div>
    <div className="passport-share-actions">
      {listing
        ? <><Button type="button" size="sm" disabled={busy} onClick={() => void share()}>{t('exchange.reshare')}</Button>
          <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => void withdraw()}>{t('exchange.withdraw')}</Button></>
        : <Button type="button" variant="primary" disabled={busy} onClick={() => void share()}>{t('exchange.share')}</Button>}
    </div>
  </div>;
}
