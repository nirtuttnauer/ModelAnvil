import { mkdirSync, writeFileSync } from 'node:fs';
import type { Browser, Page } from '@playwright/test';
import { api, projectId, read, waitingBuild } from './builds';
import { expect, projectSwitcher, signUp, test, unique, uniqueEmail } from './fixtures';

/**
 * Every role signs in as a real person and tries every kind of action.
 *
 * The owner signs up and invites one teammate per role through the Team access
 * form; each teammate joins through the "Join your team" screen. Then each person
 * tries each action from their own browser session, the same way the web app
 * calls the API, and the result must match the role rules exactly: allowed from
 * the action's minimum role up, refused (403) below it. The matrix is written to
 * test-results/roles/matrix.md.
 */

const ROLES = ['viewer', 'reviewer', 'engineer', 'manager', 'admin', 'owner'] as const;
type Role = typeof ROLES[number];
const RANK: Record<Role, number> = { viewer: 0, reviewer: 1, engineer: 2, manager: 3, admin: 4, owner: 5 };

type Session = { role: Role; page: Page; email: string };
type World = {
  projectA: string; projectB: string; team: string;
  perRole: Record<Role, { rename: string; remove: string; changeRole: string; removeMember: string; makeOwner: string; editShared: string }>;
  viewerShared: string;
};
type Check = { action: string; min: Role | null; run: (s: Session, w: World) => Promise<number>; allowed?: (status: number) => boolean };

async function call(page: Page, method: string, path: string, body?: unknown, project?: string): Promise<number> {
  const csrf = (await page.context().cookies()).find(c => c.name === 'csrftoken')?.value ?? '';
  const headers: Record<string, string> = { 'X-CSRFToken': csrf, 'Content-Type': 'application/json' };
  if (project) headers['X-Project-ID'] = project;
  const response = await page.request.fetch(path, { method, headers, data: body === undefined ? undefined : JSON.stringify(body) });
  return response.status();
}

async function json<T>(page: Page, method: string, path: string, body?: unknown, project?: string): Promise<T> {
  const csrf = (await page.context().cookies()).find(c => c.name === 'csrftoken')?.value ?? '';
  const headers: Record<string, string> = { 'X-CSRFToken': csrf, 'Content-Type': 'application/json' };
  if (project) headers['X-Project-ID'] = project;
  const response = await page.request.fetch(path, { method, headers, data: body === undefined ? undefined : JSON.stringify(body) });
  expect(response.ok(), `${method} ${path}: ${response.status()} ${await response.text()}`).toBe(true);
  return await response.json() as T;
}

const list = <T,>(r: T[] | { results: T[] }) => Array.isArray(r) ? r : r.results;

const CHECKS: Check[] = [
  { action: 'See data sources', min: 'viewer', run: (s, w) => call(s.page, 'GET', '/api/v1/data-sources/', undefined, w.projectA) },
  { action: 'See teammates and their roles', min: 'viewer', run: s => call(s.page, 'GET', '/api/v1/memberships/') },
  {
    action: 'Record an accept or reject decision', min: 'reviewer',
    // No finished comparison exists, so passing the role check ends at "not found".
    run: (s, w) => call(s.page, 'POST', `/api/v1/evaluation-runs/${crypto.randomUUID()}/record-decision/`, { outcome: 'accept' }, w.projectA),
    allowed: status => status === 404,
  },
  { action: 'Add a data source', min: 'engineer', run: (s, w) => call(s.page, 'POST', '/api/v1/data-sources/', { name: unique(`src-${s.role}`), kind: 'upload', configuration: {} }, w.projectA) },
  { action: 'Rename a data source', min: 'engineer', run: (s, w) => call(s.page, 'PATCH', `/api/v1/data-sources/${w.perRole[s.role].rename}/`, { name: unique('renamed') }, w.projectA) },
  { action: 'Delete a data source', min: 'engineer', run: (s, w) => call(s.page, 'DELETE', `/api/v1/data-sources/${w.perRole[s.role].remove}/`, undefined, w.projectA) },
  { action: 'Create a project', min: 'manager', run: (s, w) => call(s.page, 'POST', '/api/v1/projects/', { team: w.team, slug: unique('p'), name: unique('Project') }) },
  {
    action: 'Share a data source with another project', min: 'manager',
    run: (s, w) => call(s.page, 'POST', '/api/v1/project-grants/', { project: w.projectA, granted_to_project: w.projectB, resource_type: 'datasource', resource_id: w.perRole[s.role].rename, role: 'viewer' }),
  },
  { action: 'Set a budget', min: 'admin', run: s => call(s.page, 'POST', '/api/v1/budget-policies/', { name: unique('budget'), period: 'monthly', unit: 'training_steps', limit_amount: '1000' }) },
  { action: 'Invite a teammate', min: 'admin', run: s => call(s.page, 'POST', '/api/v1/accounts/invitations/', { email: uniqueEmail(), role: 'viewer' }) },
  { action: "Change a teammate's role", min: 'admin', run: (s, w) => call(s.page, 'PATCH', `/api/v1/memberships/${w.perRole[s.role].changeRole}/`, { role: 'reviewer' }) },
  { action: 'Remove a teammate', min: 'admin', run: (s, w) => call(s.page, 'DELETE', `/api/v1/memberships/${w.perRole[s.role].removeMember}/`) },
  { action: 'Make someone an owner', min: 'owner', run: (s, w) => call(s.page, 'PATCH', `/api/v1/memberships/${w.perRole[s.role].makeOwner}/`, { role: 'owner' }) },
  { action: 'Other project: see a source shared as viewer', min: 'viewer', run: (s, w) => call(s.page, 'GET', `/api/v1/data-sources/${w.viewerShared}/`, undefined, w.projectB) },
  { action: 'Other project: change a source shared as viewer', min: null, run: (s, w) => call(s.page, 'PATCH', `/api/v1/data-sources/${w.viewerShared}/`, { name: unique('nope') }, w.projectB) },
  { action: 'Other project: change a source shared as engineer', min: 'engineer', run: (s, w) => call(s.page, 'PATCH', `/api/v1/data-sources/${w.perRole[s.role].editShared}/`, { name: unique('shared-edit') }, w.projectB) },
];

async function openTeam(page: Page) {
  await page.goto('/#overview');
  await page.reload();
  const summary = page.locator('summary', { hasText: 'Team access' }).first();
  await expect(summary).toBeVisible();
  const open = await summary.evaluate(el => (el.parentElement as HTMLDetailsElement).open);
  if (!open) await summary.click();
}

async function join(browser: Browser, email: string, code: string, role: Role): Promise<Page> {
  const page = await (await browser.newContext()).newPage();
  await page.goto('/');
  // The welcome screen settles once the server status arrives; keep asking for the join form until it shows.
  await expect(async () => {
    await page.getByRole('button', { name: 'Have an invitation code? Join your team' }).click({ timeout: 2_000 });
    await expect(page.getByRole('heading', { name: 'Join your team' })).toBeVisible({ timeout: 1_000 });
  }).toPass();
  await page.getByLabel('Your name').fill(`Test ${role}`);
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Invitation code').fill(code);
  await page.getByLabel('Password').fill(`${role}-password-123`);
  await page.getByRole('button', { name: 'Join workspace' }).click();
  await expect(page.getByRole('navigation', { name: 'Main navigation' })).toBeVisible();
  return page;
}

test('each role can do exactly what it allows, through real sign-ins', async ({ page, browser }) => {
  test.setTimeout(240_000);
  const ownerEmail = uniqueEmail();
  await signUp(page, { name: 'Role Owner', email: ownerEmail, password: 'role-owner-password-1' });
  const sessions: Session[] = [{ role: 'owner', page, email: ownerEmail }];

  // Invite one teammate per role through the Team access form, and join through the Join screen.
  await openTeam(page);
  for (const role of ROLES.filter(r => r !== 'owner')) {
    const email = uniqueEmail();
    await page.getByLabel('Teammate email').fill(email);
    await page.getByLabel('Role', { exact: true }).selectOption(role);
    await page.getByRole('button', { name: 'Create invitation' }).click();
    const codeField = page.getByLabel('Invitation code');
    await expect(codeField).not.toHaveValue('');
    const code = await codeField.inputValue();
    await page.getByRole('button', { name: 'Hide invitation code' }).click();
    sessions.push({ role, page: await join(browser, email, code, role), email });
  }

  // The owner sets up what each person will act on.
  const projectA = list(await json<{ id: string; name: string }[] | { results: { id: string; name: string }[] }>(page, 'GET', '/api/v1/projects/'))[0].id;
  const team = list(await json<{ id: string }[] | { results: { id: string }[] }>(page, 'GET', '/api/v1/teams/'))[0].id;
  const projectB = (await json<{ id: string }>(page, 'POST', '/api/v1/projects/', { team, slug: unique('other'), name: 'Other project' })).id;
  const source = async (name: string) => (await json<{ source_id: string }>(page, 'POST', '/api/v1/data-sources/', { name: unique(name), kind: 'upload', configuration: {} }, projectA)).source_id;
  const member = async (prefix: string) => (await json<{ id: string }>(page, 'POST', '/api/v1/memberships/', { email: `${unique(prefix)}@example.com`, role: 'viewer' })).id;
  const share = (id: string, role: string) => json(page, 'POST', '/api/v1/project-grants/', { project: projectA, granted_to_project: projectB, resource_type: 'datasource', resource_id: id, role });
  const viewerShared = await source('shared-viewer');
  await share(viewerShared, 'viewer');
  const perRole = {} as World['perRole'];
  for (const role of ROLES) {
    const editShared = await source(`shared-engineer-${role}`);
    await share(editShared, 'engineer');
    perRole[role] = { rename: await source(`rename-${role}`), remove: await source(`remove-${role}`), changeRole: await member('change'),
      removeMember: await member('remove'), makeOwner: await member('owner'), editShared };
  }
  const world: World = { projectA, projectB, team, perRole, viewerShared };

  const results: Record<string, Record<Role, { status: number; allowed: boolean; expected: boolean }>> = {};
  for (const check of CHECKS) {
    results[check.action] = {} as Record<Role, { status: number; allowed: boolean; expected: boolean }>;
    for (const session of sessions) {
      const status = await check.run(session, world);
      const allowed = check.allowed ? check.allowed(status) : status >= 200 && status < 300;
      const expected = check.min !== null && RANK[session.role] >= RANK[check.min];
      results[check.action][session.role] = { status, allowed, expected };
    }
  }

  // What the Team access panel shows each person.
  mkdirSync('test-results/roles', { recursive: true });
  const ui: Record<string, Record<Role, { allowed: boolean; expected: boolean }>> = {
    'Team panel names your role': {} as Record<Role, { allowed: boolean; expected: boolean }>,
    'Team panel offers invites and role changes': {} as Record<Role, { allowed: boolean; expected: boolean }>,
  };
  for (const session of sessions) {
    await openTeam(session.page);
    const panel = session.page.locator('#workspace-content');
    await expect(panel.getByRole('heading', { name: 'What each role can do' })).toBeVisible();
    const label = session.role[0].toUpperCase() + session.role.slice(1);
    const namesRole = await panel.getByText(`${label} (you)`).isVisible();
    const canManage = await session.page.getByLabel('Teammate email').isVisible();
    ui['Team panel names your role'][session.role] = { allowed: namesRole, expected: true };
    ui['Team panel offers invites and role changes'][session.role] = { allowed: canManage, expected: RANK[session.role] >= RANK.admin };
    await session.page.screenshot({ path: `test-results/roles/team-${session.role}.png`, fullPage: false });
  }

  const cell = (r: { allowed: boolean; expected: boolean; status?: number }) =>
    `${r.allowed ? 'yes' : 'no'}${r.status ? ` (${r.status})` : ''}${r.allowed === r.expected ? '' : ' MISMATCH'}`;
  const rows = [...Object.entries(results), ...Object.entries(ui)].map(([action, byRole]) =>
    `| ${action} | ${ROLES.map(role => cell(byRole[role])).join(' | ')} |`);
  writeFileSync('test-results/roles/matrix.md', [`| Action | ${ROLES.join(' | ')} |`, `|---|${ROLES.map(() => '---').join('|')}|`, ...rows].join('\n') + '\n');
  writeFileSync('test-results/roles/matrix.json', JSON.stringify({ api: results, ui }, null, 2));

  const mismatches = [...Object.entries(results), ...Object.entries(ui)].flatMap(([action, byRole]) =>
    ROLES.filter(role => byRole[role].allowed !== byRole[role].expected).map(role => `${action} as ${role}: ${JSON.stringify(byRole[role])}`));
  expect(mismatches).toEqual([]);
  // Refusals must be real refusals, not other errors that happen to block the action.
  for (const [action, byRole] of Object.entries(results)) {
    for (const role of ROLES) {
      if (!byRole[role].expected) expect(byRole[role].status, `${action} as ${role}`).toBe(403);
    }
  }

  // A role change applies to the person's open session right away.
  const engineer = sessions.find(s => s.role === 'engineer')!;
  const members = list(await json<{ id: string; email: string }[] | { results: { id: string; email: string }[] }>(page, 'GET', '/api/v1/memberships/'));
  const engineerMembership = members.find(m => m.email === engineer.email)!;
  await json(page, 'PATCH', `/api/v1/memberships/${engineerMembership.id}/`, { role: 'viewer' });
  expect(await call(engineer.page, 'POST', '/api/v1/data-sources/', { name: unique('after-demotion'), kind: 'upload', configuration: {} }, projectA)).toBe(403);
  await json(page, 'PATCH', `/api/v1/memberships/${engineerMembership.id}/`, { role: 'engineer' });
  expect(await call(engineer.page, 'POST', '/api/v1/data-sources/', { name: unique('after-promotion'), kind: 'upload', configuration: {} }, projectA)).toBe(201);
  // Removing someone signs them out everywhere.
  await call(page, 'DELETE', `/api/v1/memberships/${engineerMembership.id}/`);
  expect(await call(engineer.page, 'GET', '/api/v1/data-sources/', undefined, projectA)).toBe(401);
  await expect(projectSwitcher(page)).toBeVisible();
});

test('builder, reviewer and viewer each get their part of the same waiting blind test', async ({ page, browser }) => {
  test.setTimeout(150_000);
  const build = await waitingBuild(page);
  const project = await projectId(page), path = `/api/v1/model-builds/${build.build_id}/`;
  const people = {} as Record<'engineer' | 'reviewer' | 'viewer', Page>;
  for (const role of ['engineer', 'reviewer', 'viewer'] as const) {
    const email = uniqueEmail();
    const invitation = await api<{ invite_code: string }>(page, 'POST', '/api/v1/accounts/invitations/', { email, role });
    people[role] = await join(browser, email, invitation.invite_code, role);
  }
  const { engineer, reviewer, viewer } = people;
  const buttons = (who: Page) => ({
    approve: who.getByRole('button', { name: 'Approve and train' }), correct: who.getByRole('button', { name: 'Correct case 1', exact: true }),
    add: who.getByRole('button', { name: 'Add a case' }), cancel: who.getByRole('button', { name: 'Cancel build' }),
  });

  // The builder has the test and the build around it.
  await engineer.goto(`/#training?tab=configure&build=${build.build_id}`);
  for (const button of Object.values(buttons(engineer))) await expect(button).toBeVisible();

  // Reviewer and viewer start from the waiting build on their Overview.
  for (const who of [reviewer, viewer]) {
    await who.goto('/#overview');
    await expect(who.getByText(/^(Review|View-only) workspace:/)).toBeVisible();
    await expect(who.getByRole('button', { name: 'Describe a model' })).toHaveCount(0);
    await who.locator(`a[href="#overview?build=${build.build_id}"]`).click();
  }
  // The Overview says the same about every waiting build, so look inside the opened one.
  await expect(viewer.locator('.build-approve').getByText('Your role can look at it but not change it.')).toBeVisible();
  await expect(viewer.getByRole('region', { name: 'Blind test cases' }).getByRole('row')).toHaveCount(31);
  for (const button of Object.values(buttons(viewer))) await expect(button).toHaveCount(0);
  await expect(buttons(reviewer).approve).toBeVisible();
  await expect(buttons(reviewer).cancel).toHaveCount(0);

  // The API holds the same line for everything a role cannot do.
  const edit = { method: 'PATCH', url: `${path}test-cases/c3/`, body: { checked: true } };
  for (const [who, refused] of [
    [viewer, [edit, { method: 'POST', url: `${path}test-cases/`, body: { input: 'x', expected: 'billing' } }, { method: 'DELETE', url: `${path}test-cases/c3/` }, { method: 'POST', url: `${path}approve/` }]],
    [reviewer, []],
  ] as [Page, { method: string; url: string; body?: unknown }[]][]) {
    for (const { method, url, body } of [...refused, { method: 'POST', url: '/api/v1/model-builds/', body: {} }, ...['cancel', 'resume', 'deploy'].map(action => ({ method: 'POST', url: `${path}${action}/`, body: {} }))]) {
      expect(await call(who, method, url, body, project), `${method} ${url}`).toBe(403);
    }
  }

  // The reviewer corrects a case and approves; the builder sees who did.
  const other = build.test_cases[0].expected === 'billing' ? 'access' : 'billing';
  await buttons(reviewer).correct.click();
  await reviewer.getByLabel('Right answer').selectOption(other);
  await reviewer.getByRole('button', { name: 'Save', exact: true }).click();
  await expect(reviewer.getByText('Changed by Test reviewer')).toBeVisible();
  await buttons(reviewer).approve.click();
  for (const who of [reviewer, viewer, engineer]) await expect(who.getByText(/Test approved by Test reviewer, /)).toBeVisible({ timeout: 15_000 });
  await expect(reviewer.getByRole('button', { name: /Carry on|Cancel build/ })).toHaveCount(0);
  const kept = await read(page, build.build_id);
  expect(kept.test_cases[0].expected).toBe(other);
  if (['queued', 'running'].includes(kept.status)) await api(page, 'POST', `${path}cancel/`, {});
});
