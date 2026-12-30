import { useState } from 'react';
import { Disclosure, KeyValueList } from '../ui';
import { Identifier } from '../shared/Identifier';
import { ModelPassport } from '../run-detail/ModelPassport';
import { resourceHash } from '../../api/resource-routes';
import { runHash } from '../../api/runs';
import type { BuiltVersion } from '../../api/built-models';
import { t } from '../../i18n';
import { madeName } from '../../api/made-names';

/** The records behind a version, each one click away: nobody has to look one up by its ID. Closed until asked for. */
export function VersionDetails({ version, token }: { version: BuiltVersion; token: string }) {
  const [open, setOpen] = useState(false);
  const none = <span className="muted">{t('built.details.none')}</span>;
  const { training_run: run, model_version_id: files, dataset_version: data, test_version: test } = version;
  return <Disclosure variant="card" summary={t('built.details', { version: version.version })} open={open} onToggle={event => setOpen(event.currentTarget.open)}>
    {open && <div className="model-details">
      <KeyValueList items={[
        { key: 'run', label: t('built.details.run'), value: run ? <a href={runHash('training', run)}>{t('built.details.openRun')}</a> : none },
        { key: 'files', label: t('built.details.files'), value: files ? <a href={resourceHash('model-version', files)}>{t('built.details.openFiles')}</a> : none },
        { key: 'data', label: t('built.details.data'), value: data ? <a href={resourceHash('dataset-revision', data.id)} dir="auto">{t('built.details.dataName', { name: madeName(data.name), version: data.version })}</a> : none },
        { key: 'test', label: t('built.details.test'), value: test ? <><Identifier value={test.digest} label={t('built.details.test')} display="code" /> <small className="muted">{t('built.details.testHint')}</small></> : none },
        { key: 'build', label: t('built.details.build'), value: <Identifier value={version.build_id} label={t('built.details.build')} display="code" /> },
      ]} />
      {run && files && <ModelPassport runId={run} token={token} />}
    </div>}
  </Disclosure>;
}
