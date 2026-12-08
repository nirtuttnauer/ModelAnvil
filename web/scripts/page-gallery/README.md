# Page gallery

Renders every page of the web app from Storybook's demo workspace (desktop light, desktop dark and phone) and builds a
static gallery page that groups them by area.

```sh
cd web
npm run page-gallery -- --start        # starts Storybook on 6006, or reuses one that is already running
```

Output goes to `web/.screenshots/page-gallery/` (git-ignored):

- `index.html`: the gallery page (copied from this folder)
- `pages.js` / `pages.json`: page list, routes, user story IDs and screenshot sizes, plus the commit they were rendered from
- `img/<page>-<light|dark|phone>.webp`

Options: `--only <regex>` renders a subset of page keys, `--out <dir>` changes the output folder, `--stories <file>`
points at the user stories doc (default `docs/product/user-stories.md`; IDs are matched to pages by the first hash
route on each story's "Where:" line), `--chromium <path>` sets the browser (also `CHROMIUM_PATH`).

Pages are listed in `catalog.mjs`. When the app gains a page, add it there. Pages with a Storybook screen story use it;
others open their route from the Overview story. Requests without demo data are reported as "demo data gaps" on the
page's card; add fixtures under `src/stories/` to close them.

The folder is self-contained, so it can be published as is: every file is referenced by a relative path.
