import { t, type MessageKey } from '../i18n/index.ts';
import { register } from '../i18n/messages/areas/register.ts';

const KEYS = new Map(Object.entries(register).filter(([key]) => key.startsWith('tools.')).map(([key, row]) => [row[0].replace('{place}', 'Connect agents'), key as MessageKey]));

/** A tool's name, or why it cannot be used, in the reader's language. The server sends English; other text, such as a name a person gave, stays as sent. */
export function toolWords(text = ''): string {
  const key = KEYS.get(text);
  return key ? t(key, { place: t('settings.connectAgents') }) : text;
}
