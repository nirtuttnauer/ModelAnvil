import { t, type MessageKey } from '../i18n/index.ts';

const LEVELS: Record<string, MessageKey> = {
  configuration_only: 'evidence.configuration_only',
  simulation: 'evidence.simulation',
  fixture: 'evidence.simulation',
  integrated_execution: 'evidence.integrated_execution',
  hardware_qualified: 'evidence.hardware_qualified',
  unknown: 'evidence.unknown',
};

export function evidenceTitle(level?: string) {
  return t(LEVELS[level || ''] ?? LEVELS.unknown);
}

export function productionTitle(qualified?: boolean) {
  return t(qualified ? 'evidence.production' : 'evidence.noProduction');
}
