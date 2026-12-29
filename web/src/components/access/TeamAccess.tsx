import { t } from '../../i18n';
import { useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { statusLabel } from '../../api/status';
import { Button, Card, Notice, RecordTable, Section, Select, StatusBadge, TextControl } from '../ui';

type RoleOption = { id: string; summary: string };
type Member = { id: string; email: string; name?: string; role: string; can_manage?: boolean };
type Invitation = { id: string; email: string; role: string; expires_at: string; status: string };
type Access = { invitations: Invitation[]; members: Member[]; roles?: RoleOption[]; member_limit?: number | null; seats_used?: number };
type Created = { invite_code?: string; email?: string; role?: string; delivery?: string };
type Status = { can_invite?: boolean; role?: string | null; email?: string | null };

/** What each role can do, strongest first. Shown to everyone so the rules are never a surprise. */
const ROLES = ['owner', 'admin', 'manager', 'engineer', 'reviewer', 'viewer'] as const;
/** The role's rule in the person's language; a role this app does not know keeps the server's own words. */
const canDo = (id: string, summary = '') => (ROLES as readonly string[]).includes(id) ? t(`team.can.${id as typeof ROLES[number]}`) : summary;

/** How the code reached the person. The server says it in English, so its three sentences have their own keys. */
const DELIVERY = { 'Share this one-time code privately. It expires in 72 hours.': 'team.ready.share', 'The invitation code was emailed. You can also share the code below privately.': 'team.ready.emailed',
  'The invitation email could not be sent. Share this one-time code privately instead.': 'team.ready.notSent' } as const;
const delivered = (text?: string) => !text ? t('team.ready.share') : Object.hasOwn(DELIVERY, text) ? t(DELIVERY[text as keyof typeof DELIVERY]) : text;

function RoleGuide({ current }: { current?: string | null }) {
  return <Section level={3} title={t('team.guide')}>
    <div className="table-scroll" tabIndex={0}><RecordTable>
      <thead><tr><th>{t('team.role')}</th><th>{t('team.can')}</th></tr></thead>
      <tbody>{ROLES.map(id => <tr key={id} aria-current={id === current ? 'true' : undefined}>
        <td>{id === current ? <strong>{t('team.you', { name: statusLabel(id) })}</strong> : statusLabel(id)}</td><td>{canDo(id)}</td></tr>)}</tbody>
    </RecordTable></div>
    <p>{t('team.shareNote')}</p>
  </Section>;
}

type MembershipRow = { id: string; email: string; role: string };

/** Read-only team view for people who cannot manage access. */
function TeamRoster({ token, status, refreshKey }: { token: string; status: Status; refreshKey: number }) {
  const [members, setMembers] = useState<MembershipRow[] | null>(null);
  const [error, setError] = useState('');
  useEffect(() => { const c = new AbortController();
    apiRequest<MembershipRow[] | { results: MembershipRow[] }>('/api/v1/memberships/', token, { signal: c.signal })
      .then(r => { if (!c.signal.aborted) setMembers(Array.isArray(r) ? r : r.results); })
      .catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [token, refreshKey]);
  return <Section title={t('team.title')} description={t('team.view.body')}>
    {status.role && <Notice tone="info" role="status"><p>{t('team.yours', { role: statusLabel(status.role), summary: canDo(status.role) })}</p></Notice>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {members && <div className="table-scroll" tabIndex={0}><RecordTable>
      <thead><tr><th>{t('team.member')}</th><th>{t('team.role')}</th></tr></thead>
      <tbody>{members.map(m => <tr key={m.id}><td>{m.email === status.email ? t('team.you', { name: m.email }) : m.email}</td><td>{statusLabel(m.role)}</td></tr>)}</tbody>
    </RecordTable></div>}
    <RoleGuide current={status.role} />
  </Section>;
}

export function TeamAccess({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [access, setAccess] = useState<Access | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [email, setEmail] = useState(''); const [role, setRole] = useState('reviewer');
  const [created, setCreated] = useState<Created | null>(null);
  const [error, setError] = useState(''); const [busy, setBusy] = useState(false); const [retry, setRetry] = useState(0);
  useEffect(() => { const c = new AbortController();
    apiRequest<Status>('/api/v1/accounts/status/', token, { signal: c.signal }).then(async status => {
      if (!c.signal.aborted) setStatus(status);
      if (!status.can_invite) { if (!c.signal.aborted) setAccess(null); return; }
      const result = await apiRequest<Access>('/api/v1/accounts/invitations/', token, { signal: c.signal });
      if (!c.signal.aborted) { setAccess(result); setError(''); }
    }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); }); return () => c.abort();
  }, [token, refreshKey, retry]);
  async function change(path: string, method: string, body?: object) {
    setBusy(true); setError('');
    try { const result = await apiRequest<Created>(path, token, { method, ...(body ? { body: JSON.stringify(body) } : {}) });
      if (result?.invite_code) { setCreated(result); setEmail(''); } setRetry(v => v + 1);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  if (!access && status && !status.can_invite && status.role) return <TeamRoster token={token} status={status} refreshKey={refreshKey} />;
  if (!access) return error ? <Notice tone="error" role="alert"><span>{error}</span><Button type="button" onClick={() => setRetry(v => v + 1)}>{t('team.retry')}</Button></Notice> : null;
  const roles = access.roles?.length ? access.roles : [{ id: 'reviewer', summary: t('team.can.reviewer') }];
  const chosen = roles.find(r => r.id === role) ?? roles[0];
  const pending = access.invitations.filter(i => i.status === 'pending');
  const full = !!access.member_limit && (access.seats_used ?? 0) >= access.member_limit;
  const seats = access.member_limit ? t('team.seats', { used: access.seats_used ?? access.members.length, limit: access.member_limit }) : '';
  return <Section title={t('team.title')} description={t('team.invite.body')}>
    <form data-ui="form" onSubmit={e => { e.preventDefault(); void change('/api/v1/accounts/invitations/', 'POST', { email: email.trim(), role: chosen.id }); }}>
      <div data-ui="field-grid">
        <TextControl label={t('team.email')} type="email" autoComplete="off" required value={email} disabled={busy || full} onChange={e => setEmail(e.target.value)} />
        <Select label={t('team.role')} value={chosen.id} disabled={busy || full} onChange={e => setRole(e.target.value)} hint={canDo(chosen.id, chosen.summary)}
          options={roles.map(r => ({ value: r.id, label: statusLabel(r.id) }))} />
      </div>
      <div data-ui="actions"><Button variant="primary" disabled={busy || full || !email.trim()}>{t('team.create')}</Button>{seats && <small>{seats}</small>}</div>
    </form>
    {full && <Notice tone="caution">{t('team.full')}</Notice>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {created && <Card tone="accent" padded role="status"><div data-ui="form">
      <p>{t('team.ready', { email: created.email ?? '', role: statusLabel(created.role ?? 'reviewer').toLowerCase() })} {delivered(created.delivery)} {t('team.ready.once')}</p>
      <div data-ui="field-grid"><TextControl label={t('team.code')} readOnly value={created.invite_code} autoComplete="off" /></div>
      <div data-ui="actions"><Button type="button" onClick={() => setCreated(null)}>{t('team.code.hide')}</Button></div>
    </div></Card>}
    <div className="table-scroll" tabIndex={0}><RecordTable><caption>{t('team.members', { count: access.members.length })}</caption>
      <thead><tr><th>{t('team.member')}</th><th>{t('team.role')}</th><th>{t('team.actions')}</th></tr></thead>
      <tbody>{access.members.map(m => {
        const manageable = m.can_manage ?? m.role !== 'owner';
        return <tr key={m.id}><td>{m.name && m.name !== m.email ? <>{m.name}<br /><small>{m.email}</small></> : m.email}</td>
          <td>{manageable && roles.some(r => r.id === m.role)
            ? <Select aria-label={t('team.roleFor', { email: m.email })} value={m.role} disabled={busy} onChange={e => void change(`/api/v1/memberships/${m.id}/`, 'PATCH', { role: e.target.value })}
                options={roles.map(r => ({ value: r.id, label: statusLabel(r.id) }))} />
            : statusLabel(m.role)}</td>
          <td>{manageable && <Button type="button" size="sm" disabled={busy} aria-label={t('team.removeFor', { email: m.email })} onClick={() => void change(`/api/v1/memberships/${m.id}/`, 'DELETE')}>{t('team.remove')}</Button>}</td></tr>;
      })}</tbody>
    </RecordTable></div>
    {!!access.invitations.length && <Section level={3} title={pending.length ? t('team.invitationsPending', { count: pending.length }) : t('team.invitations')}>
      <div className="table-scroll" tabIndex={0}><RecordTable>
        <thead><tr><th>{t('team.col.email')}</th><th>{t('team.role')}</th><th>{t('team.col.status')}</th><th>{t('team.col.expires')}</th><th>{t('team.actions')}</th></tr></thead>
        <tbody>{access.invitations.map(i => <tr key={i.id}><td>{i.email}</td><td>{statusLabel(i.role)}</td><td><StatusBadge status={i.status} /></td><td>{new Date(i.expires_at).toLocaleString()}</td><td>{i.status === 'pending' && <Button type="button" size="sm" disabled={busy} aria-label={t('team.revokeFor', { email: i.email })} onClick={() => void change(`/api/v1/accounts/invitations/${i.id}/`, 'DELETE')}>{t('team.revoke')}</Button>}</td></tr>)}</tbody>
      </RecordTable></div>
    </Section>}
    <RoleGuide current={status?.role} />
  </Section>;
}
