import { Badge, Section, StatusBadge, When } from '../ui';
import { modelHash, type BuiltModelDetail, type BuiltVersion } from '../../api/built-models';
import { outcomeKey } from '../../api/model-builds';
import { t, type MessageKey } from '../../i18n';
import { madeName } from '../../api/made-names';

/** Whether a version is live; anything else says how its build stands. */
export function VersionBadge({ version }: { version: BuiltVersion }) {
  if (version.live) return <StatusBadge status="live" tone="success" label={t('built.state.live')} />;
  return <StatusBadge status={version.status} tone={version.status === 'waiting' ? 'caution' : version.status === 'completed' ? 'neutral' : undefined} label={t(`build.status.${version.status}` as MessageKey)} />;
}

/** Every version of a model, newest first. The address names the open one, so Back and a reload keep it. */
export function ModelVersions({ model, shown }: { model: BuiltModelDetail; shown: number }) {
  return <Section title={t('built.versions')} description={t('built.versionsIntro')}>
    <ol className="model-versions" reversed>
      {model.versions.map(version => {
        const { evaluation, test_version: test } = version;
        return <li key={version.build_id}>
          <a href={modelHash(model.model_id, version.version)} aria-current={version.version === shown ? 'true' : undefined}>{t('built.version', { version: version.version })}</a>
          <span><VersionBadge version={version} /></span>
          <span className="model-version-score">{evaluation
            ? <>{t('built.score', { passed: evaluation.trained_passed, cases: evaluation.cases })} <Badge>{t(outcomeKey(evaluation))}</Badge></>
            : <span className="muted">{t('built.noScore')}</span>}</span>
          <small className="muted">{test && <span dir="auto">{t('built.testUsed', { name: madeName(test.name), version: test.version })}</span>}<When value={version.finished_at || version.created_at} /></small>
        </li>;
      })}
    </ol>
  </Section>;
}
