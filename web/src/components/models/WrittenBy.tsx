import type { RowSources } from '../../api/passport';
import { tp, t } from '../../i18n';
import { TeacherTerms } from './TeacherTerms';

const KINDS = ['teacher', 'person', 'corrected', 'uploaded', 'not_recorded'] as const;

/** A published passport leaves out the address of a private provider. */
const provider = (teacher: RowSources['teachers'][number]) => teacher.provider || (teacher.where === 'outside' ? t('writtenBy.private') : '');

/** Who wrote the rows a model learned from. The passport and the model page show the same record, so they give the same answer. */
export function WrittenBy({ sources, id }: { sources: RowSources | null | undefined; id: string }) {
  return <section className="written-by" aria-labelledby={`written-by-${id}`}>
    <h4 id={`written-by-${id}`}>{t('writtenBy.title')}</h4>
    {!sources ? <p>{t('writtenBy.none')}</p> : <>
      <ul>{KINDS.filter(kind => sources.rows[kind]).map(kind => <li key={kind}>{tp(`writtenBy.${kind}`, sources.rows[kind])}</li>)}</ul>
      {sources.teachers.map(teacher => <div key={teacher.id}>
        <p><strong>{teacher.name || t('writtenBy.teacherUnknown')}</strong>{teacher.model && <> <code>{teacher.model}</code></>}{' '}
          <span className="muted">{teacher.where === 'this_computer' ? t('writtenBy.here') : provider(teacher) ? t('writtenBy.at', { provider: provider(teacher) }) : ''}</span></p>
        {!!teacher.corrected && <p>{tp('writtenBy.fixed', teacher.corrected)}</p>}
        <TeacherTerms terms={teacher.terms} provider={provider(teacher)} here={teacher.where === 'this_computer'} />
      </div>)}
    </>}
  </section>;
}
