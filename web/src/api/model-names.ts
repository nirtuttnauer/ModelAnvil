import { getLocale, t } from '../i18n/index.ts';
import { modelDisplayName } from './chat-input.ts';

/** The name a person gave a model and which version of it this is. `made_at` is there when two of their models share the name. */
export interface BuiltVersionName { name: string; version: number; made_at: string | null }
/** Any record that points at a model version. The technical name stays in `name` or `model_name`; files and apps may refer to it. */
export interface NamedModel { built_version?: BuiltVersionName | null; name?: string | null; model_name?: string | null; revision_no?: number; version?: number }

/** What people call a model: "support-sorter, version 2" when a build made it, otherwise its readable technical name.
 *  A sentence in the person's language, so show it without dir="auto": the model's name would decide the direction. */
export function shownModel(model: NamedModel): string {
  const built = model.built_version;
  if (!built) return modelDisplayName(model.model_name || model.name || '');
  const named = t('model.versionOf', { name: built.name, version: built.version });
  return built.made_at ? t('model.madeAt', { model: named, date: new Date(built.made_at).toLocaleString(getLocale(), { dateStyle: 'medium', timeStyle: 'short' }) }) : named;
}

/** The same, with the revision behind a technical name. A built model already says its own version. */
export function shownRevision(model: NamedModel, before = ' · r'): string {
  const revision = model.revision_no ?? model.version;
  return shownModel(model) + (model.built_version || revision === undefined ? '' : `${before}${revision}`);
}

/** The name and revision fields of a ResourcePicker option. */
export function pickedModel(model: NamedModel): { name: string; revision?: number } {
  return { name: shownModel(model), revision: model.built_version ? undefined : model.revision_no };
}

type NamedBuild = { name: string; created_at?: string; model?: { id?: string; name: string; version: number } };

/** A build, by the model it is a version of: several builds of one model carry the same name.
 *  `among` are the project's other builds: when a second model has the same name, the time tells the two apart. */
export function shownBuild(build: NamedBuild, among: NamedBuild[] = []): string {
  const model = build.model;
  if (!model) return build.name;
  const twin = among.some(other => other.model && other.model.id !== model.id && other.model.name.toLowerCase() === model.name.toLowerCase());
  return shownModel({ built_version: { name: model.name, version: model.version, made_at: twin && build.created_at || null } });
}
