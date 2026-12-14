import { Button } from '../ui';
import { Feedback } from './Feedback';
import { t } from '../../i18n';
export function ResourceState({ loading, error, onRetry }: { loading?: boolean; error?: string | null; onRetry?: () => void }) {
  if (error) return <Feedback state="error" title={error} action={onRetry && <Button type="button" onClick={onRetry}>{t('common.tryAgain')}</Button>} />;
  if (loading) return <Feedback state="loading" title={t('common.loadingData')} />;
  return null;
}
