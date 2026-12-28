import { t } from '../i18n/index.ts';

/** Who acted, as the server recorded it. Events from before names were kept have `recorded: false` or only an id. */
export interface AuditActor {
  recorded: boolean;
  type: 'person' | 'key' | 'agent' | 'worker' | 'system' | null;
  name: string;
  person: { id: string; name: string; email?: string | null } | null;
  reason: string;
}

export interface AuditEvent {
  event_id: string; actor?: AuditActor; actor_id: string | null; actor_kind: string; action: string; resource_type: string;
  resource_id: string | null; result: string; created_at: string; input_snapshot: Record<string, unknown>;
}

const personLabel = (person: AuditActor['person']) => person ? person.name || person.email || t('audit.actor.unnamedPerson') : '';

/** Who did it in one line, and under it how: whose key or agent it was, or why ModelAnvil did it. */
export function describeActor(actor: AuditActor | undefined): { who: string; how: string } {
  if (!actor?.recorded) return { who: t('audit.actor.notRecorded'), how: '' };
  const person = personLabel(actor.person);
  switch (actor.type) {
    case 'person': return { who: person || t('audit.actor.unnamedPerson'), how: '' };
    case 'key': return { who: actor.name || t('audit.actor.removedKey'), how: person ? t('audit.actor.keyBy', { person }) : t('audit.actor.key') };
    case 'agent': return { who: actor.name, how: person ? t('audit.actor.agentFor', { person }) : t('audit.actor.agent') };
    case 'worker': return { who: actor.name, how: t('audit.actor.worker') };
    default: return { who: 'ModelAnvil', how: actor.reason };
  }
}
