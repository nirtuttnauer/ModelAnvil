import { Disclosure, RecordTable, StatusBadge } from '../ui';
import { Identifier } from '../shared/Identifier';
import type { Bounded, Checkpoint } from '../../api/run-detail';
import { t } from '../../i18n';

/** Committed checkpoints for a training run, folded away. */
export function RunCheckpoints({ checkpoints }: { checkpoints: Bounded<Checkpoint> }) {
  return <Disclosure summary={`${t('train.col.checkpoints')} (${checkpoints.total})`} variant="card">
    <p className="runs-hint">{checkpoints.total === 0 ? t('run.noCheckpoint') : t('run.loadedOf', { loaded: checkpoints.rows.length, total: checkpoints.total })}</p>
    {checkpoints.rows.length > 0 && (
      <div className="table-scroll" tabIndex={0}>
        <RecordTable>
          <thead><tr><th scope="col">{t('run.step')}</th><th scope="col">{t('run.stateDigest')}</th><th scope="col">{t('run.validity')}</th><th scope="col">{t('run.contract')}</th><th scope="col">{t('run.committed')}</th></tr></thead>
          <tbody>
            {checkpoints.rows.map((checkpoint) => (
              <tr key={checkpoint.checkpoint_id}>
                <td>{checkpoint.step}</td>
                <td><Identifier value={checkpoint.state_digest} label={t('train.details.stateDigest')} display="code" /></td>
                <td><StatusBadge status={checkpoint.is_valid ? 'valid' : 'invalid'} /></td>
                <td>{checkpoint.contract_digest ? <Identifier value={checkpoint.contract_digest} label={t('run.contractDigest')} display="code" /> : t('run.notRecorded')}</td>
                <td>{new Date(checkpoint.created_at).toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </RecordTable>
      </div>
    )}
  </Disclosure>;
}
