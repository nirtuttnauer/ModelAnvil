import React from 'react';
import {
  BookOpen,
  CheckCheck,
  CircleDollarSign,
  Compass,
  Database,
  FileCode,
  Flame,
  House,
  Inbox as InboxIcon,
  Layers3,
  Library,
  MessageSquare,
  Mic,
  Moon,
  Package,
  Puzzle,
  Rocket,
  Rows3,
  Scale,
  ScanText,
  ScrollText,
  Server,
  Sparkles,
  Sun,
  Tag,
  Tags,
  Workflow,
} from 'lucide-react';
import { t, type MessageKey } from '../i18n';
import { BUILD_MODEL_HASH } from '../api/model-spec';
import type { parseResourceRoute } from '../api/resource-routes';
import type { parseRunRoute } from '../api/runs';

export type Page =
  | 'Overview'
  | 'Get Started'
  | 'Dataset Bank'
  | 'Datasets'
  | 'Label'
  | 'Annotation'
  | 'Evaluation'
  | 'Inbox'
  | 'Alignment'
  | 'Infrastructure'
  | 'Models'
  | 'Chat'
  | 'Specialists'
  | 'Audio'
  | 'Recipes'
  | 'Training'
  | 'Workflows'
  | 'RAG'
  | 'Context Lab'
  | 'Releases'
  | 'Budgets'
  | 'Plugins'
  | 'Audit'
  | 'Observability'
  | 'Model Detail'
  | 'Run Detail'
  | 'Resource Detail';

export const pages: { name: Page; icon: React.ElementType; endpoint: string; slug?: string }[] = [
  { name: 'Overview', icon: House, endpoint: '/api/v1/health/' },
  { name: 'Get Started', icon: Sparkles, endpoint: '/api/v1/health/' },
  { name: 'Dataset Bank', icon: Library, endpoint: '/api/v1/dataset-bank/sources/' },
  { name: 'Datasets', icon: Database, endpoint: '/api/v1/datasets/' },
  { name: 'Label', icon: Tag, endpoint: '/api/v1/labeling-rooms/' },
  { name: 'Annotation', icon: Tags, endpoint: '/api/v1/labeling-campaigns/' },
  { name: 'Models', icon: Package, endpoint: '/api/v1/models/' },
  { name: 'Chat', icon: MessageSquare, endpoint: '/api/v1/inference/models/' },
  { name: 'Specialists', icon: ScanText, endpoint: '/api/v1/specialists/' },
  { name: 'Audio', icon: Mic, endpoint: '/api/v1/audio/' },
  { name: 'Recipes', icon: BookOpen, endpoint: '/api/v1/recipes/' },
  { name: 'Training', icon: Flame, endpoint: '/api/v1/training-runs/' },
  { name: 'Alignment', icon: Scale, endpoint: '/api/v1/alignment-runs/' },
  { name: 'Evaluation', icon: CheckCheck, endpoint: '/api/v1/evaluation-runs/' },
  { name: 'Inbox', icon: InboxIcon, endpoint: '/api/v1/failures/summary/' },
  { name: 'Workflows', icon: Workflow, endpoint: '/api/v1/jobs/' },
  { name: 'RAG', icon: Compass, endpoint: '/api/v1/knowledge-bases/' },
  { name: 'Context Lab', icon: FileCode, endpoint: '/api/v1/context-recipes/' },
  { name: 'Releases', icon: Rocket, endpoint: '/api/v1/serving-endpoints/' },
  { name: 'Infrastructure', icon: Server, endpoint: '/api/v1/worker-pools/' },
  { name: 'Budgets', icon: CircleDollarSign, endpoint: '/api/v1/budget-policies/' },
  { name: 'Plugins', icon: Puzzle, endpoint: '/api/v1/plugins/' },
  { name: 'Audit', icon: Layers3, endpoint: '/api/v1/audit/' },
  { name: 'Observability', icon: ScrollText, endpoint: '/api/v1/observability/logs/' },
  // Reached only through links; they render in no navigation group.
  { name: 'Model Detail', icon: Package, endpoint: '/api/v1/built-models/', slug: 'model' },
  { name: 'Resource Detail', icon: Database, endpoint: '/api/v1/model-versions/', slug: 'resources' },
  { name: 'Run Detail', icon: Workflow, endpoint: '/api/v1/jobs/', slug: 'runs' },
];

export function slugFor(name: Page): string {
  return pages.find((page) => page.name === name)?.slug ?? name.toLowerCase().replaceAll(' ', '-');
}

/** Rail and title text come from the translation catalog, keyed by slug. Page names and #slugs stay English so deep links keep working. */
export function navigationLabel(name: Page): string {
  return t(`nav.${slugFor(name)}` as MessageKey);
}

export function pageTitle(name: Page): string {
  if (name === 'Overview') return t('title.overview');
  if (name === 'RAG') return t('title.rag');
  return navigationLabel(name);
}

export function pageDescription(name: Page): string {
  return t(`desc.${slugFor(name)}` as MessageKey);
}

/** Everyday work: always in the menu, without a heading. */
export const mainNavigation: Page[] = ['Overview', 'Models', 'Datasets', 'Label', 'Chat', 'Inbox'];

/** Every other page. In the menu, search and Home only for people who chose to see the Advanced tools. */
export const advancedNavigation: { key: MessageKey; names: Page[] }[] = [
  { key: 'navgroup.train', names: ['Training', 'Evaluation', 'Releases', 'Alignment', 'Audio', 'Specialists'] },
  { key: 'navgroup.dataTools', names: ['Annotation', 'Dataset Bank', 'Recipes'] },
  { key: 'navgroup.context', names: ['RAG', 'Context Lab'] },
  { key: 'navgroup.operations', names: ['Workflows', 'Observability', 'Infrastructure', 'Budgets', 'Audit', 'Plugins'] },
];

/** The menu for a role. Reviewers and viewers get only pages they can use: labeling is a reviewer's everyday work. */
export function navigationFor(role: string): { main: Page[]; advanced: { key: MessageKey; names: Page[] }[] } {
  if (role === 'reviewer') return { main: ['Overview', 'Models', 'Label', 'Annotation'], advanced: [{ key: 'navgroup.train', names: ['Evaluation', 'Releases'] }] };
  if (role === 'viewer') return { main: ['Overview', 'Models', 'Label'], advanced: [{ key: 'navgroup.train', names: ['Evaluation', 'Releases'] }, { key: 'navgroup.dataTools', names: ['Annotation'] }] };
  return { main: mainNavigation, advanced: advancedNavigation };
}

/** The Advanced path for one model, in order. Its own pages show it under their title. */
export const journeySteps: { page: Page; key: MessageKey }[] = [
  { page: 'Models', key: 'journey.model' },
  { page: 'Datasets', key: 'journey.data' },
  { page: 'Training', key: 'journey.fineTune' },
  { page: 'Evaluation', key: 'journey.evaluate' },
  { page: 'Releases', key: 'journey.release' },
];
export const journeyPages: Page[] = ['Training', 'Evaluation', 'Releases'];

/** Words people search for that are not in a page's name or description. */
export const pageKeywords: Partial<Record<Page, string>> = {
  Training: 'train fine-tune sft lora adapter', Evaluation: 'evaluate benchmark score accuracy compare', Releases: 'release deploy ship gate approve',
  Label: 'label annotate tag team images video svg audio text', Annotation: 'label labels campaign', Chat: 'chat prompt', Inbox: 'failures failure wrong mistakes', Datasets: 'data lab datasets import jsonl csv', Overview: 'overview project',
  RAG: 'retrieval documents knowledge', Observability: 'logs metrics', Infrastructure: 'workers compute gpu', Workflows: 'jobs queue', Audit: 'history who changed',
};

/** Command palette actions: everyday tasks first, then the Advanced ones, plus display settings. Only pages this person can open appear. */
export function paletteActions(visible: Page[], go: (page: Page) => void) {
  const dark = document.documentElement.dataset.theme === 'dark';
  const comfortable = document.documentElement.dataset.density === 'comfortable';
  const journey: { id: string; label: string; description: string; keywords: string; icon: React.ElementType; page: Page; hash?: string }[] = [
    { id: 'action:build', label: t('action.build'), description: t('action.build.desc'), keywords: 'create new train describe', icon: Sparkles, page: 'Get Started', hash: BUILD_MODEL_HASH },
    { id: 'action:dataset', label: t('action.examples'), description: t('action.examples.desc'), keywords: 'import upload dataset data jsonl csv', icon: Database, page: 'Datasets' },
    { id: 'action:chat', label: t('action.chat'), description: t('action.chat.desc'), keywords: 'playground prompt test reply try', icon: MessageSquare, page: 'Chat' },
    { id: 'action:fix', label: t('action.fix'), description: t('action.fix.desc'), keywords: 'inbox wrong failures improve', icon: InboxIcon, page: 'Inbox' },
    { id: 'action:fine-tune', label: t('action.fineTune'), description: t('action.fineTune.desc'), keywords: 'train sft lora adapter', icon: Flame, page: 'Training' },
    { id: 'action:evaluate', label: t('action.evaluate'), description: t('action.evaluate.desc'), keywords: 'evaluate benchmark score accuracy', icon: CheckCheck, page: 'Evaluation' },
    { id: 'action:release', label: t('action.release'), description: t('action.release.desc'), keywords: 'deploy ship gate approve', icon: Rocket, page: 'Releases' },
  ];
  const set = (key: string, value: string, event: string) => {
    localStorage.setItem(key, value);
    window.dispatchEvent(new CustomEvent(event, { detail: value }));
  };
  return [
    ...journey.filter((item) => visible.includes(item.page)).map(({ page, hash, ...item }) => ({ ...item, run: () => { if (hash) window.location.hash = hash; else go(page); } })),
    { id: 'action:theme', label: t(dark ? 'action.themeLight' : 'action.themeDark'), description: t('action.theme.desc'), keywords: 'appearance mode dark light', icon: dark ? Sun : Moon, run: () => set('modelanvil_theme', dark ? 'light' : 'dark', 'modelanvil:theme') },
    { id: 'action:density', label: t(comfortable ? 'action.densityCompact' : 'action.densityComfortable'), description: t('action.density.desc'), keywords: 'spacing compact comfortable rows', icon: Rows3, run: () => set('modelanvil_density', comfortable ? 'compact' : 'comfortable', 'modelanvil:density') },
  ];
}

/** The rail item that represents a route, including the URL-only detail routes. */
export function navigationTarget(
  active: Page,
  runRoute: ReturnType<typeof parseRunRoute>,
  resourceRoute: ReturnType<typeof parseResourceRoute>,
): Page {
  if (active === 'Model Detail') return 'Models';
  if (active === 'Resource Detail') return resourceRoute?.kind === 'model-version' ? 'Models' : 'Datasets';
  if (active === 'Run Detail') return runRoute?.kind === 'training' ? 'Training' : runRoute?.kind === 'evaluation' ? 'Evaluation' : 'Workflows';
  return active;
}

/** The menu item that stands for a page. A page outside the menu belongs to the everyday page about the same thing, or to none. */
export function placeInMenu(target: Page, visible: Page[]): Page | null {
  if (visible.includes(target)) return target;
  const home: Partial<Record<Page, Page>> = { 'Get Started': 'Overview', Training: 'Models', Evaluation: 'Models', Releases: 'Models', Annotation: 'Datasets', 'Dataset Bank': 'Datasets', Recipes: 'Datasets' };
  const place = home[target];
  return place && visible.includes(place) ? place : null;
}

export function currentPage(): Page {
  const slug = window.location.hash.slice(1).split('?')[0].split('/')[0];
  return pages.find((p) => (p.slug ?? p.name.toLowerCase().replaceAll(' ', '-')) === slug)?.name || 'Overview';
}
