import { useEffect, useState } from 'react';
import { Monitor, Moon, Sun } from 'lucide-react';
import { SegmentedControl } from './primitives';

type Theme = 'light' | 'dark' | 'system';

export function ThemeControl() {
  const [density, setDensity] = useState<'compact' | 'comfortable'>(() => localStorage.getItem('modelanvil_density') === 'comfortable' ? 'comfortable' : 'compact');
  useEffect(() => {
    document.documentElement.dataset.density = density;
    localStorage.setItem('modelanvil_density', density);
  }, [density]);
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = localStorage.getItem('modelanvil_theme');
    return saved === 'dark' || saved === 'system' ? saved : 'light';
  });
  useEffect(() => {
    // The command palette changes these too; follow it so both controls agree.
    const onTheme = (event: Event) => { const value = (event as CustomEvent<string>).detail; if (value === 'light' || value === 'dark' || value === 'system') setTheme(value); };
    const onDensity = (event: Event) => { const value = (event as CustomEvent<string>).detail; if (value === 'compact' || value === 'comfortable') setDensity(value); };
    window.addEventListener('modelanvil:theme', onTheme); window.addEventListener('modelanvil:density', onDensity);
    return () => { window.removeEventListener('modelanvil:theme', onTheme); window.removeEventListener('modelanvil:density', onDensity); };
  }, []);
  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const apply = () => { document.documentElement.dataset.theme = theme === 'system' ? (media.matches ? 'dark' : 'light') : theme; };
    apply();
    localStorage.setItem('modelanvil_theme', theme);
    media.addEventListener('change', apply);
    return () => media.removeEventListener('change', apply);
  }, [theme]);
  return <>
    <div className="theme-control"><span>Theme</span><SegmentedControl<Theme> label="Color theme" value={theme} onChange={setTheme} options={[
      { value: 'light', label: <><Sun size={14} aria-hidden="true" />Light</> },
      { value: 'dark', label: <><Moon size={14} aria-hidden="true" />Dark</> },
      { value: 'system', label: <><Monitor size={14} aria-hidden="true" />System</> },
    ]} /></div>
    <div className="theme-control"><span>Density</span><SegmentedControl<'compact' | 'comfortable'> label="Layout density" value={density} onChange={setDensity} options={[
      { value: 'compact', label: 'Compact' }, { value: 'comfortable', label: 'Comfortable' },
    ]} /></div>
  </>;
}
