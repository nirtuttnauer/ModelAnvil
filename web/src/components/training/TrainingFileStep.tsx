import { useEffect, useRef, useState } from 'react';
import { Button, FileInput, Notice } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { readGuidedValue } from '../../api/guided-training';
import { columnMappingError, fixedMessage, needsColumns, type FixCode, type TrainingColumnMapping, type TrainingDatasetValidation, type TrainingSourceInspection } from '../../api/training-dataset';
import { DatasetValidationWarnings, TrainingSourcePreview } from './TrainingDatasetPreview';
import { t } from '../../i18n';

export type TrainingFile = ReturnType<typeof useTrainingFile>;

/** One file of examples: read its columns, check every row with the chosen mapping, and offer one-click fixes with undo. */
export function useTrainingFile({ token, mappingJson, setMappingJson, setError, onFileChange }: {
  token: string; mappingJson: string; setMappingJson(value: string): void; setError(message: string): void;
  /** Runs whenever the chosen file changes, also after a fix or an undo. */
  onFileChange?(file: File | null): void;
}) {
  const mapping = readGuidedValue<TrainingColumnMapping>(mappingJson) || { mode: 'auto' as const };
  const [file, setFile] = useState<File | null>(null);
  const [inspection, setInspection] = useState<TrainingSourceInspection | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [validation, setValidation] = useState<TrainingDatasetValidation | null>(null);
  const [checking, setChecking] = useState(false);
  const [retry, setRetry] = useState(0);
  const [fixing, setFixing] = useState(false);
  const [fixed, setFixed] = useState<{ previous: File; message: string; code: FixCode } | null>(null);
  const keepMapping = useRef('');
  const problem = inspection ? columnMappingError(mapping, inspection.columns) : null;

  useEffect(() => {
    const controller = new AbortController(); setInspection(null);
    if (!file) { setInspecting(false); return () => controller.abort(); }
    setInspecting(true); setError('');
    const body = new FormData(); body.append('file', file);
    void apiRequest<TrainingSourceInspection>('/api/v1/fine-tuning/inspect-source/', token, { method: 'POST', body, signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) { setInspection(value); setMappingJson(keepMapping.current || JSON.stringify(value.recommended_mapping)); keepMapping.current = ''; } })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); })
      .finally(() => { if (!controller.signal.aborted) setInspecting(false); });
    return () => controller.abort();
  }, [file, token, retry]);

  useEffect(() => {
    const controller = new AbortController();
    setValidation(null); setChecking(false);
    if (!file || !inspection || problem) return () => controller.abort();
    if (JSON.stringify(inspection.validation?.mapping) === mappingJson) {
      setValidation(inspection.validation ?? null); return () => controller.abort();
    }
    setChecking(true);
    const timer = setTimeout(() => {
      const body = new FormData(); body.append('file', file); body.append('source_mapping', mappingJson);
      void apiRequest<TrainingSourceInspection>('/api/v1/fine-tuning/inspect-source/', token, { method: 'POST', body, signal: controller.signal })
        .then(value => { if (!controller.signal.aborted) { setValidation(value.validation ?? null); setError(''); } })
        .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); })
        .finally(() => { if (!controller.signal.aborted) setChecking(false); });
    }, 200);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [file, inspection, mappingJson, token, retry]);

  function change(value: File | null) { setFixed(null); setFile(value); setError(''); onFileChange?.(value); }

  async function fixRows(code: FixCode, rows: number[]) {
    if (!file) return;
    setFixing(true); setError('');
    try {
      const body = new FormData(); body.append('file', file); body.append('rows', JSON.stringify(rows));
      const result = await apiRequest<{ content: string; media_type: string; removed: number }>('/api/v1/fine-tuning/drop-rows/', token, { method: 'POST', body });
      const previous = file;
      keepMapping.current = mappingJson;
      change(new File([result.content], file.name, { type: result.media_type }));
      setFixed({ previous, message: fixedMessage(result.removed), code });
    } catch (e) { setError(errorMessage(e)); } finally { setFixing(false); }
  }

  function undo() {
    if (!fixed) return;
    keepMapping.current = mappingJson;
    change(fixed.previous);
  }

  return { file, change, mapping, setMapping: (value: TrainingColumnMapping) => { setMappingJson(JSON.stringify(value)); setError(''); },
    inspection, inspecting, validation, checking, fixing, fixed, fixRows, undo, retry: () => { if (inspection) keepMapping.current = mappingJson; setRetry(value => value + 1); },
    /** Every row can be read with the chosen columns, so the file can be prepared. */
    ready: !!file && !!inspection && !problem && !checking && !!validation?.can_prepare };
}

export function TrainingFileInput({ source, label, hint, disabled, onPick }: { source: TrainingFile; label: string; hint?: string; disabled?: boolean; onPick?(): void }) {
  return <FileInput label={label} selectedName={source.file?.name ?? null} accept=".jsonl,.json,.csv" aria-describedby={source.inspection && !needsColumns(source.inspection, source.mapping) ? 'training-dataset-validation' : undefined}
    aria-invalid={source.validation && !source.validation.can_prepare ? true : undefined} onChange={event => { onPick?.(); source.change(event.target.files?.[0] ?? null); }} disabled={disabled} hint={hint} />;
}

/** The chosen file's rows, its column choices, and what the check found. `brief` lists only what stops the file from being
 *  read, for a page that goes on to check the rows itself. */
export function TrainingFileReview({ source, disabled, brief }: { source: TrainingFile; disabled?: boolean; brief?: boolean }) {
  return <>
    {source.inspection && <TrainingSourcePreview inspection={source.inspection} mapping={source.mapping} disabled={!!disabled} brief={brief} onChange={source.setMapping} />}
    {source.fixed && <Notice tone="success" className="guided-fixed" role="status"><span>{source.fixed.message}</span><Button type="button" size="sm" variant="quiet" onClick={source.undo} disabled={disabled}>{t('guided.undo')}</Button></Notice>}
    {source.inspection && !needsColumns(source.inspection, source.mapping) && (brief && source.ready ? <p id="training-dataset-validation" role="status" className="muted">{t('own.read', { count: source.inspection.row_count })}</p>
      : <DatasetValidationWarnings report={source.validation} checking={source.checking} onFix={(code, rows) => void source.fixRows(code, rows)} fixing={source.fixing || disabled || source.checking} />)}
  </>;
}
