# Accessibility

ModelAnvil targets WCAG 2.2 AA in both Forge themes. These are the rules the web app follows and the checks that hold them.

## Keyboard

- Every control is reachable with Tab and has a visible focus ring (`--focus`, 2px outline). Inputs use the softer `--ring` shadow plus a transparent outline, so the ring still shows in Windows forced-colors mode.
- `Ctrl/⌘ K` opens "Go to a page". `?` opens the keyboard shortcuts list (also in Settings).
- Tabs (`TabList`) use roving focus: arrows move and select, Home and End jump, and arrows follow the reading direction in right-to-left languages.
- Modal dialogs use the native `<dialog>` (`showModal`), which traps focus and returns it to the opener. Drawers that are not modal (System monitor, Active jobs) call `useFocusReturn` to move focus in on open and back on close.
- While the phone navigation covers the page, the header controls and page content are `inert`, so Tab stays in the rail and its toggle. Escape closes it.
- A field that is busy (the chat message box while a reply streams) is read-only with `aria-disabled`, never `disabled`, so focus is not dropped to the page.

## Screen readers

- `announce(message)` (in `components/primitives/announce.ts`) speaks through two shared, visually hidden live regions. Use it for events that have no focused element: page changes, work starting and finishing.
- Streaming text is never a live region. The chat transcript is `role="log"` with `aria-live="off"`; the app announces "Generating a response…" once and reads the finished reply once (shortened to about 600 characters). Blind comparisons stay anonymous.
- Client-side page changes announce the page name.
- Errors use `role="alert"`; progress and confirmations use `role="status"`.
- Icon-only buttons need an `aria-label`. When a button shows text, the accessible name must contain that text (axe `label-content-name-mismatch`).

## Motion and colour

- `prefers-reduced-motion: reduce` removes all animations and transitions (`base.css`).
- Contrast pairs for both themes are checked by `web/tests/accessibility.test.mjs`: 4.5:1 for text, 3:1 for control borders and the focus ring on every surface. A token change that breaks a pair fails `npm test`.
- The light primary button gradient only darkens from the action colour, so white label text stays at 4.6:1 or more everywhere on the button.

## Checks

- `npm test` runs the contrast and keyboard helper tests.
- Storybook runs axe at error level for every story (`a11y: { test: 'error' }`).
- `web/e2e/accessibility.spec.ts` (Playwright) runs axe (WCAG 2.0–2.2 A/AA plus best practice) against the real app: eight main screens in light and dark, sign-in, the shortcuts dialog, and Hebrew right to left. It also checks keyboard and screen-reader behaviour that axe can't see: focus stays in the chat box after sending, the finished reply is announced once, page changes are announced, and Tab stays inside the open phone menu. `axe-core` is a pinned dev dependency.
