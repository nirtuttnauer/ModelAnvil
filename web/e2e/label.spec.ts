import type { Page } from '@playwright/test';
import { axeViolations, expect, join, openPage, signUp, test, uniqueEmail } from './fixtures';

/**
 * A team labels together: one person drops every kind of file and opens a room, teammates join from browsers of their
 * own. Answers stay hidden until they are due, the same answer settles an item, a different one becomes a talk.
 */
const DRAWING = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 120"><rect width="200" height="120" fill="#eef4fb"/><g><path d="M50 60 L90 30 L130 60Z" fill="#c0563b"/><rect x="58" y="60" width="64" height="44" fill="#f3d9a4"/></g><circle cx="165" cy="28" r="14" fill="#f5b83d"/></svg>';

/** A small street scene, drawn by the browser. */
async function picture(page: Page, seed: number): Promise<Buffer> {
  return Buffer.from(await page.evaluate(seed => {
    const canvas = document.createElement('canvas'); canvas.width = 640; canvas.height = 400;
    const pen = canvas.getContext('2d')!;
    const fill = (color: string, x: number, y: number, w: number, h: number) => { pen.fillStyle = color; pen.fillRect(x, y, w, h); };
    fill('#a9d6f5', 0, 0, 640, 400); fill('#7dae6c', 0, 290, 640, 110); fill('#e8d3a8', 60, 150, 170, 150); fill('#6b4a35', 125, 230, 40, 70);
    fill('#c9483f', 330 + seed * 40, 240, 170, 50); fill('#8e2f2a', 365 + seed * 40, 205, 95, 40);
    pen.fillStyle = '#222'; for (const x of [365, 465]) { pen.beginPath(); pen.arc(x + seed * 40, 292, 18, 0, 7); pen.fill(); }
    return canvas.toDataURL('image/png').split(',')[1];
  }, seed), 'base64');
}

/** Two seconds of a beep, silence and a beep. */
function beep(): Buffer {
  const rate = 8000, count = rate * 2, file = Buffer.alloc(44 + count * 2);
  file.write('RIFF', 0); file.writeUInt32LE(36 + count * 2, 4); file.write('WAVEfmt ', 8); file.writeUInt32LE(16, 16); file.writeUInt16LE(1, 20); file.writeUInt16LE(1, 22);
  file.writeUInt32LE(rate, 24); file.writeUInt32LE(rate * 2, 28); file.writeUInt16LE(2, 32); file.writeUInt16LE(16, 34); file.write('data', 36); file.writeUInt32LE(count * 2, 40);
  for (let at = 0; at < count; at++) file.writeInt16LE(at > 5000 && at < 10000 ? 0 : Math.round(Math.sin(at / 3) * 12000), 44 + at * 2);
  return file;
}

async function newRoom(page: Page, files: { name: string; mimeType: string; buffer: Buffer }[] | string[], fill: { question: string; tool?: string; labels: string[]; needed?: string }) {
  await openPage(page, 'label', 'Label');
  await page.locator('input[type=file]').setInputFiles(files as never);
  await page.getByLabel('What do you want to know about each item?').fill(fill.question);
  if (fill.tool) await page.getByRole('button', { name: fill.tool, exact: true }).click();
  for (const label of fill.labels) { await page.getByLabel('Labels', { exact: true }).fill(label); await page.keyboard.press('Enter'); }
  if (fill.needed) await page.getByLabel('Answers for each item').selectOption(fill.needed);
  await page.getByRole('button', { name: 'Start labeling' }).click();
  await expect(page.locator('.label-stage')).toBeVisible();
}
const choice = (page: Page, name: string) => page.locator('.label-choices').getByRole('button', { name });
/** An invitation from this person's own workspace, through the sign-in their browser holds. */
async function invite(owner: Page, role: string): Promise<{ email: string; code: string }> {
  const email = uniqueEmail();
  return { email, code: await owner.evaluate(async ([email, role]) => {
    const csrf = decodeURIComponent(document.cookie.split('; ').find(one => one.startsWith('csrftoken='))?.slice(10) ?? '');
    const headers = { 'Content-Type': 'application/json', 'X-Workspace': 'account', 'X-CSRFToken': csrf };
    return (await (await fetch('/api/v1/accounts/invitations/', { method: 'POST', headers, body: JSON.stringify({ email, role }) })).json()).invite_code as string;
  }, [email, role]) };
}

test('three people label the same picture together, talk, and settle it', async ({ page: owner, browser }, info) => {
  test.setTimeout(150_000);
  await signUp(owner, { name: 'Dana Levi', email: uniqueEmail(), password: 'label-owner-password-1' });
  const people = [owner];
  for (const role of ['reviewer', 'engineer']) { const { email, code } = await invite(owner, role); people.push(await join(browser, email, code, role)); }
  const [, omer, noa] = people;
  await newRoom(owner, await Promise.all([0, 1].map(async seed => ({ name: `street-${seed}.png`, mimeType: 'image/png', buffer: await picture(owner, seed) }))), { question: 'What do you see first?', labels: ['Car', 'House', 'Person'] });

  const address = owner.url().replace(/(label\/[^/]+).*/, '$1');
  await owner.getByRole('button', { name: 'Label together' }).click();
  await expect(owner.getByRole('heading', { name: 'Everyone answers' })).toBeVisible();
  for (const mate of [omer, noa]) {
    await mate.goto(address);
    await expect(mate.getByText('Dana Levi started labeling together.')).toBeVisible();
    await mate.getByRole('button', { name: 'Join the team' }).click();
  }
  const present = owner.locator('.label-present li');
  await expect(present).toHaveCount(3);

  // Number keys answer. Nobody sees what was chosen, only that it was.
  await owner.keyboard.press('1');
  await expect(omer.locator('.label-present').getByLabel('Answered')).toHaveCount(1);
  await expect(omer.locator('.label-others')).toHaveCount(0);
  await omer.keyboard.press('2');
  await omer.screenshot({ path: info.outputPath('waiting.png') });
  await choice(noa, 'Car').click();
  for (const page of people) await expect(page.getByRole('heading', { name: 'Different answers. Talk it over.' })).toBeVisible();
  await expect(owner.locator('.label-others li')).toHaveCount(3);

  // A remark becomes a rule on every screen, one person changes their mind, and the item settles for all.
  await noa.getByLabel('Say something about this item').fill('The largest thing wins');
  await noa.getByLabel('Make it a rule for the whole room').check();
  await noa.getByRole('button', { name: 'Send' }).click();
  await expect(omer.locator('.label-rules')).toContainText('The largest thing wins');
  await owner.screenshot({ path: info.outputPath('talk.png') });
  expect(await axeViolations(owner)).toEqual([]);
  await omer.keyboard.press('1');
  for (const page of people) await expect(page.getByRole('heading', { name: 'You agree!' })).toBeVisible();

  // Two people press "next" at the same moment and the team moves one item.
  await Promise.all([owner, noa].map(page => page.getByRole('button', { name: 'Next item' }).click()));
  for (const page of people) await expect(page.locator('.label-foot')).toContainText('Item 2');
  for (const page of people) await page.keyboard.press('2');
  for (const page of people) await expect(page.getByText('2 of 2 settled')).toBeVisible();
  await owner.keyboard.press('Enter');
  for (const page of people) await expect(page.getByText('Everything is settled')).toBeVisible();
  await owner.getByRole('button', { name: 'Results' }).first().click();
  await expect(owner.getByText('Labels the team mixes up')).toBeVisible();
  await owner.screenshot({ path: info.outputPath('results.png') });
});

test('every kind of file can be marked, each in its own way', async ({ page }, info) => {
  test.setTimeout(120_000);
  await signUp(page, { name: 'Mark Er', email: uniqueEmail(), password: 'label-marks-password-1' });
  await newRoom(page, [
    { name: 'street.png', mimeType: 'image/png', buffer: await picture(page, 0) }, { name: 'house.svg', mimeType: 'image/svg+xml', buffer: Buffer.from(DRAWING) },
    { name: 'car.webm', mimeType: 'video/webm', buffer: (await import('node:fs')).readFileSync(new URL('./fixtures/car.webm', import.meta.url)) },
    { name: 'call.wav', mimeType: 'audio/wav', buffer: beep() }, { name: 'mail.txt', mimeType: 'text/plain', buffer: Buffer.from('Hi 😀 Dana, the red car is mine.\n') },
  ], { question: 'Where is it?', tool: 'Mark parts', labels: ['Vehicle', 'Building'] });
  await expect(page.getByText('5 items added.')).toBeVisible();
  await page.getByRole('button', { name: 'Close', exact: true }).click();
  const marks = page.locator('.label-marks li'), done = page.getByRole('button', { name: 'Done' });

  // Image: draw a box, then change it with the keyboard.
  const image = (await page.locator('.label-frame img').boundingBox())!;
  await page.mouse.move(image.x + image.width * 0.5, image.y + image.height * 0.5); await page.mouse.down();
  await page.mouse.move(image.x + image.width * 0.8, image.y + image.height * 0.78, { steps: 5 }); await page.mouse.up();
  await expect(marks).toHaveCount(1);
  await page.keyboard.press('2');
  await expect(marks).toContainText('Building');
  await page.keyboard.press('1');
  await expect(marks).toContainText('Vehicle');
  await page.screenshot({ path: info.outputPath('image.png') });
  expect(await axeViolations(page)).toEqual([]);
  await page.keyboard.press('Enter');

  // Drawing: a click takes the shape itself, and one press widens it to the whole house.
  await expect(page.locator('.label-foot')).toContainText('house.svg');
  await page.keyboard.press('2');
  await page.locator('.label-drawing-host rect').nth(1).click();
  await expect(marks).toHaveCount(1);
  await page.getByRole('button', { name: 'Take the whole group' }).click();
  await page.screenshot({ path: info.outputPath('drawing.png') });
  expect(await axeViolations(page)).toEqual([]);
  await done.click();

  // Video: a key starts a mark and ends it, and a box marks one moment.
  await expect(page.locator('.label-foot')).toContainText('car.webm');
  const position = page.getByLabel('Position');
  await expect(position).toHaveAttribute('max', /^[23]/);
  await page.keyboard.press('1');
  await position.fill('1.5');
  await page.keyboard.press('1');
  await expect(marks).toContainText('0:00.0 – 0:01.5');
  const frame = (await page.locator('.label-frame video').boundingBox())!;
  await page.mouse.move(frame.x + frame.width * 0.3, frame.y + frame.height * 0.5); await page.mouse.down();
  await page.mouse.move(frame.x + frame.width * 0.6, frame.y + frame.height * 0.8, { steps: 5 }); await page.mouse.up();
  await expect(marks).toHaveCount(2);
  await page.screenshot({ path: info.outputPath('video.png') });
  expect(await axeViolations(page)).toEqual([]);
  await done.click();

  // Sound: the same keys, over a picture of the sound.
  await expect(page.locator('.label-foot')).toContainText('call.wav');
  await expect(page.locator('.label-wave')).toBeVisible();
  await page.keyboard.press('2');
  await position.fill('0.6');
  await page.keyboard.press('2');
  await expect(marks).toHaveCount(1);
  await page.screenshot({ path: info.outputPath('sound.png') });
  expect(await axeViolations(page)).toEqual([]);
  await done.click();

  // Text: choose words with the mouse.
  const text = page.locator('.label-text');
  await expect(text).toContainText('the red car is mine');
  await page.keyboard.press('1');
  await text.evaluate(element => { const words = element.querySelector('[data-start]')!.firstChild!, at = words.textContent!.indexOf('red car'); getSelection()!.setBaseAndExtent(words, at, words, at + 7); });
  await choice(page, 'Vehicle').click();
  await expect(marks).toContainText('red car');
  await page.screenshot({ path: info.outputPath('text.png') });
  expect(await axeViolations(page)).toEqual([]);
  await done.click();

  await expect(page.getByText('Everything is settled')).toBeVisible();
  await page.getByRole('button', { name: 'Results' }).first().click();
  const file = page.waitForEvent('download');
  await page.getByRole('button', { name: 'JSONL file' }).click();
  const rows = (await (await import('node:fs/promises')).readFile(await (await file).path(), 'utf8')).trim().split('\n').map(line => JSON.parse(line));
  expect(rows.map(row => row.kind)).toEqual(['image', 'svg', 'video', 'audio', 'text']);
  expect(rows[4].marks).toEqual([{ start: 15, end: 22, label: 'Vehicle' }]);
  expect(rows[0]).toMatchObject({ width: 640, height: 400 });
});

test('an empty file is not counted as ready, and every room proposes a name of its own', async ({ page }, info) => {
  await signUp(page, { name: 'Name Er', email: uniqueEmail(), password: 'label-names-password-1' });
  const text = (name: string, body: string) => ({ name, mimeType: 'text/plain', buffer: Buffer.from(body) }), name = page.getByLabel('Room name');
  const bring = async (files: ReturnType<typeof text>[]) => { await openPage(page, 'label', 'Label'); await page.locator('input[type=file]').setInputFiles(files); };
  await bring([text('nothing.txt', '')]);
  await expect(page.locator('.label-brought')).toHaveText('1 empty file will be left out.');
  for (const label of ['Yes', 'No']) { await page.getByLabel('Labels', { exact: true }).fill(label); await page.keyboard.press('Enter'); }
  await expect(page.getByRole('button', { name: 'Start labeling' })).toBeDisabled();
  await page.getByRole('button', { name: 'Cancel' }).click();

  const files = [text('mail.txt', 'Hello'), text('note.txt', 'Goodbye'), text('nothing.txt', '')];
  await bring(files);
  await expect(page.locator('.label-brought')).toHaveText('2 files or lines are ready. 1 empty file will be left out.');
  await expect(name).toHaveValue('mail and 1 more');
  await page.screenshot({ path: info.outputPath('new-room.png') });
  await page.getByRole('button', { name: 'Cancel' }).click();
  for (const proposed of ['Is it kind', 'Is it kind 2']) {
    await newRoom(page, files as never, { question: 'Is it kind?', labels: ['Yes', 'No'] });
    await page.goto('/#label');
    await expect(page.locator('.label-rooms strong', { hasText: new RegExp(`^${proposed}$`) })).toBeVisible();
  }
});
