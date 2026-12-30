import { errorMessage } from '../../api/client';
import type { HardwareWorker } from '../../api/model-hardware';
import { listRead } from '../../api/shared-reads';
import { useShared } from '../shared/useShared';

const NONE: HardwareWorker[] = [];

export function useHardwareInventory(token: string) {
  const { data, dataUpdatedAt, error } = useShared({ ...listRead<HardwareWorker>(token, '/api/v1/worker-inventory/'), refetchInterval: 10_000 });
  return { workers: error ? NONE : data ?? NONE, reportedAt: dataUpdatedAt, error: error ? errorMessage(error) : '' };
}
