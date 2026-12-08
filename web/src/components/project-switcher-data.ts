export interface SwitcherProject { id: string; name: string; description?: string }

/** Projects matching a search, by name or description, in their listed order. */
export function filterProjects<P extends SwitcherProject>(projects: P[], query: string): P[] {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return projects;
  return projects.filter(project => {
    const text = `${project.name} ${project.description ?? ''}`.toLowerCase();
    return words.every(word => text.includes(word));
  });
}
