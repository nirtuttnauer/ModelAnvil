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
export const ROLE_GUIDE: RoleOption[] = [
  { id: 'owner', summary: 'Everything, including making someone else an owner.' },
  { id: 'admin', summary: 'Manager access plus teammates, workers, compute and settings.' },
  { id: 'manager', summary: 'Engineer access plus spending limits, approving versions, sharing between projects and project setup.' },
  { id: 'engineer', summary: 'Can add examples and models, train, test and put a version live.' },
  { id: 'reviewer', summary: 'Can look at everything and record accept or reject decisions, and check and approve blind tests.' },
  { id: 'viewer', summary: 'Can look at every project, example set and model, but cannot change anything.' },
];

function RoleGuide({ current }: { current?: string | null }) {
  return <Section level={3} title="What each role can do">
    <div className="table-scroll" tabIndex={0}><RecordTable>
      <thead><tr><th>Role</th><th>Can do</th></tr></thead>
      <tbody>{ROLE_GUIDE.map(r => <tr key={r.id} aria-current={r.id === current ? 'true' : undefined}>
        <td>{r.id === current ? <strong>{statusLabel(r.id)} (you)</strong> : statusLabel(r.id)}</td><td>{r.summary}</td></tr>)}</tbody>
    </RecordTable></div>
    <p>When another project shares something with yours, the share has a role too. A viewer share lets you use it but not change it.</p>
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
  const mine = ROLE_GUIDE.find(r => r.id === status.role);
  return <Section title="Team access" description="Everyone sees the same projects, data and models; roles decide who can change them.">
    {status.role && <Notice tone="info" role="status"><p>{`Your role: ${statusLabel(status.role)}. ${mine?.summary ?? ''} Ask an admin to change your role or to invite someone.`}</p></Notice>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {members && <div className="table-scroll" tabIndex={0}><RecordTable>
      <thead><tr><th>Member</th><th>Role</th></tr></thead>
      <tbody>{members.map(m => <tr key={m.id}><td>{m.email}{m.email === status.email ? ' (you)' : ''}</td><td>{statusLabel(m.role)}</td></tr>)}</tbody>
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
  if (!access) return error ? <Notice tone="error" role="alert"><span>{error}</span><Button type="button" onClick={() => setRetry(v => v + 1)}>Retry team access</Button></Notice> : null;
  const roles = access.roles?.length ? access.roles : [{ id: 'reviewer', summary: 'Can look at everything and record accept or reject decisions, and check and approve blind tests.' }];
  const chosen = roles.find(r => r.id === role) ?? roles[0];
  const pending = access.invitations.filter(i => i.status === 'pending');
  const full = !!access.member_limit && (access.seats_used ?? 0) >= access.member_limit;
  const seats = access.member_limit ? `${access.seats_used ?? access.members.length} of ${access.member_limit} seats used, counting pending invitations.` : '';
  return <Section title="Team access" description="Invite your team and choose what each person can do. Everyone sees the same projects, data and models; roles decide who can change them.">
    <form data-ui="form" onSubmit={e => { e.preventDefault(); void change('/api/v1/accounts/invitations/', 'POST', { email: email.trim(), role: chosen.id }); }}>
      <div data-ui="field-grid">
        <TextControl label="Teammate email" type="email" autoComplete="off" required value={email} disabled={busy || full} onChange={e => setEmail(e.target.value)} />
        <Select label="Role" value={chosen.id} disabled={busy || full} onChange={e => setRole(e.target.value)} hint={chosen.summary}
          options={roles.map(r => ({ value: r.id, label: statusLabel(r.id) }))} />
      </div>
      <div data-ui="actions"><Button variant="primary" disabled={busy || full || !email.trim()}>Create invitation</Button>{seats && <small>{seats}</small>}</div>
    </form>
    {full && <Notice tone="caution">This workspace is at its member limit. Revoke an unused invitation or remove a member to invite someone new.</Notice>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {created && <Card tone="accent" padded role="status"><div data-ui="form">
      <p>Invitation for {created.email} as {statusLabel(created.role ?? 'reviewer').toLowerCase()} is ready. {created.delivery ?? 'Share this one-time code privately. It expires in 72 hours.'} The code is shown only now.</p>
      <div data-ui="field-grid"><TextControl label="Invitation code" readOnly value={created.invite_code} autoComplete="off" /></div>
      <div data-ui="actions"><Button type="button" onClick={() => setCreated(null)}>Hide invitation code</Button></div>
    </div></Card>}
    <div className="table-scroll" tabIndex={0}><RecordTable><caption>Members ({access.members.length})</caption>
      <thead><tr><th>Member</th><th>Role</th><th>Actions</th></tr></thead>
      <tbody>{access.members.map(m => {
        const manageable = m.can_manage ?? m.role !== 'owner';
        return <tr key={m.id}><td>{m.name && m.name !== m.email ? <>{m.name}<br /><small>{m.email}</small></> : m.email}</td>
          <td>{manageable && roles.some(r => r.id === m.role)
            ? <Select aria-label={`Role for ${m.email}`} value={m.role} disabled={busy} onChange={e => void change(`/api/v1/memberships/${m.id}/`, 'PATCH', { role: e.target.value })}
                options={roles.map(r => ({ value: r.id, label: statusLabel(r.id) }))} />
            : statusLabel(m.role)}</td>
          <td>{manageable && <Button type="button" size="sm" disabled={busy} aria-label={`Remove access for ${m.email}`} onClick={() => void change(`/api/v1/memberships/${m.id}/`, 'DELETE')}>Remove access</Button>}</td></tr>;
      })}</tbody>
    </RecordTable></div>
    {!!access.invitations.length && <Section level={3} title={pending.length ? `Invitations (${pending.length} pending)` : 'Invitations'}>
      <div className="table-scroll" tabIndex={0}><RecordTable>
        <thead><tr><th>Email</th><th>Role</th><th>Status</th><th>Expires</th><th>Actions</th></tr></thead>
        <tbody>{access.invitations.map(i => <tr key={i.id}><td>{i.email}</td><td>{statusLabel(i.role)}</td><td><StatusBadge status={i.status} /></td><td>{new Date(i.expires_at).toLocaleString()}</td><td>{i.status === 'pending' && <Button type="button" size="sm" disabled={busy} aria-label={`Revoke invitation for ${i.email}`} onClick={() => void change(`/api/v1/accounts/invitations/${i.id}/`, 'DELETE')}>Revoke invitation</Button>}</td></tr>)}</tbody>
      </RecordTable></div>
    </Section>}
    <RoleGuide current={status?.role} />
  </Section>;
}
