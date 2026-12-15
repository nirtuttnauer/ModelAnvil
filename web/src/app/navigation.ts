import React from 'react';
import {
  Activity,
  BookOpen,
  CheckCheck,
  CircleDollarSign,
  Compass,
  Database,
  FileCode,
  Flame,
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
  Tags,
  Workflow,
} from 'lucide-react';
import { t, type MessageKey } from '../i18n';
import type { parseResourceRoute } from '../api/resource-routes';
import type { parseRunRoute } from '../api/runs';

export type Page =
  | 'Overview'
  | 'Get Started'
  | 'Dataset Bank'
  | 'Datasets'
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
  | 'Run Detail'
  | 'Resource Detail';

export const pages: { name: Page; icon: React.ElementType; endpoint: string; slug?: string }[] = [
  { name: 'Overview', icon: Activity, endpoint: '/api/v1/health/' },
  { name: 'Get Started', icon: Sparkles, endpoint: '/api/v1/health/' },
  { name: 'Dataset Bank', icon: Library, endpoint: '/api/v1/dataset-bank/sources/' },
  { name: 'Datasets', icon: Database, endpoint: '/api/v1/datasets/' },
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
  // Reached only through a run deep link; it renders in no navigation group.
  { name: 'Resource Detail', icon: Database, endpoint: '/api/v1/model-versions/', slug: 'resources' },
  { name: 'Run Detail', icon: Workflow, endpoint: '/api/v1/jobs/', slug: 'runs' },
];

export function slugFor(name: Page): string {
  return pages.find((page) => page.name === name)?.slug ?? name.toLowerCase().replaceAll(' ', '-');
}

/**
 * Extra #hash names a page answers to, so the URL that matches its visible label works:
 * #playground opens Chat (the "Playground" in the rail), #fine-tune opens Training, and so on.
 * Add one line here to support another alias; the page's own slug keeps working.
 */
export const hashAliases: Record<string, Page> = {
  playground: 'Chat',
  'fine-tune': 'Training',
  evaluate: 'Evaluation',
  'release-gate': 'Releases',
  'data-lab': 'Datasets',
};

/** The page a #hash slug names, following a registered alias back to the page. */
export function pageForSlug(slug: string): Page | undefined {
  const aliased = hashAliases[slug];
  if (aliased) return aliased;
  return pages.find((page) => (page.slug ?? page.name.toLowerCase().replaceAll(' ', '-')) === slug)?.name;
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

export const navigationGroups: { label: string; key: MessageKey; names: Page[] }[] = [
  { label: 'Workspace', key: 'navgroup.workspace', names: ['Overview', 'Datasets', 'Models', 'Training', 'Evaluation', 'Inbox', 'Releases', 'Audit', 'Chat'] },
  { label: 'Data', key: 'navgroup.data', names: ['Annotation', 'Dataset Bank', 'Recipes'] },
  { label: 'Develop', key: 'navgroup.develop', names: ['Audio', 'Specialists', 'Alignment'] },
  { label: 'Context', key: 'navgroup.context', names: ['RAG', 'Context Lab'] },
  { label: 'Operations', key: 'navgroup.operations', names: ['Workflows', 'Observability', 'Infrastructure', 'Budgets', 'Plugins'] },
];

/** The main small-model journey, in order. Each page shows it under its title with a link to the next step. */
export const journeySteps: { page: Page; key: MessageKey }[] = [
  { page: 'Models', key: 'journey.model' },
  { page: 'Datasets', key: 'journey.data' },
  { page: 'Training', key: 'journey.fineTune' },
  { page: 'Evaluation', key: 'journey.evaluate' },
  { page: 'Releases', key: 'journey.release' },
];

export const reviewNavigation: { label: string; key: MessageKey; names: Page[] }[] = [
  { label: 'Workspace', key: 'navgroup.workspace', names: ['Overview', 'Annotation', 'Evaluation', 'Releases'] },
];

/** Command palette actions: the common next steps of the model journey, plus display settings. Only pages this person can open appear. */
export function paletteActions(visible: Page[], go: (page: Page) => void) {
  const dark = document.documentElement.dataset.theme === 'dark';
  const comfortable = document.documentElement.dataset.density === 'comfortable';
  const journey: { id: string; label: string; description: string; keywords: string; icon: React.ElementType; page: Page }[] = [
    { id: 'action:fine-tune', label: t('action.fineTune'), description: t('action.fineTune.desc'), keywords: 'train sft lora adapter', icon: Flame, page: 'Training' },
    { id: 'action:dataset', label: t('action.dataset'), description: t('action.dataset.desc'), keywords: 'import data jsonl csv examples', icon: Database, page: 'Datasets' },
    { id: 'action:model', label: t('action.model'), description: t('action.model.desc'), keywords: 'download import register weights', icon: Package, page: 'Models' },
    { id: 'action:chat', label: t('action.chat'), description: t('action.chat.desc'), keywords: 'playground prompt test reply', icon: MessageSquare, page: 'Chat' },
    { id: 'action:evaluate', label: t('action.evaluate'), description: t('action.evaluate.desc'), keywords: 'evaluate benchmark score accuracy', icon: CheckCheck, page: 'Evaluation' },
    { id: 'action:release', label: t('action.release'), description: t('action.release.desc'), keywords: 'deploy ship gate approve', icon: Rocket, page: 'Releases' },
  ];
  const set = (key: string, value: string, event: string) => {
    localStorage.setItem(key, value);
    window.dispatchEvent(new CustomEvent(event, { detail: value }));
  };
  return [
    ...journey.filter((item) => visible.includes(item.page)).map(({ page, ...item }) => ({ ...item, run: () => go(page) })),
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
  if (active === 'Resource Detail') return resourceRoute?.kind === 'model-version' ? 'Models' : 'Datasets';
  if (active === 'Run Detail') return runRoute?.kind === 'training' ? 'Training' : runRoute?.kind === 'evaluation' ? 'Evaluation' : 'Workflows';
  return active;
}

export function currentPage(): Page {
  const slug = window.location.hash.slice(1).split('?')[0].split('/')[0];
  return pageForSlug(slug) || 'Overview';
}
