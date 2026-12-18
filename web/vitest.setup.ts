// Each story starts from a clean browser storage: a story that leaves a token or
// draft behind must not change the result of the next file's stories.
import { beforeEach } from 'vitest';

beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});
