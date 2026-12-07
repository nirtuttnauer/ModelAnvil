import { useEffect, useState } from 'react';
import { Monitor, Moon, Sun } from 'lucide-react';
import { SegmentedControl } from './primitives';
import { t } from '../i18n';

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
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const apply = () => { document.documentElement.dataset.theme = theme === 'system' ? (media.matches ? 'dark' : 'light') : theme; };
    apply();
    localStorage.setItem('modelanvil_theme', theme);
    media.addEventListener('change', apply);
    return () => media.removeEventListener('change', apply);
  }, [theme]);
  return <>
    <div className="theme-control"><span>{t('theme.label')}</span><SegmentedControl<Theme> label={t('theme.aria')} value={theme} onChange={setTheme} options={[
      { value: 'light', label: <><Sun size={14} aria-hidden="true" />{t('theme.light')}</> },
      { value: 'dark', label: <><Moon size={14} aria-hidden="true" />{t('theme.dark')}</> },
      { value: 'system', label: <><Monitor size={14} aria-hidden="true" />{t('theme.system')}</> },
    ]} /></div>
    <div className="theme-control"><span>{t('density.label')}</span><SegmentedControl<'compact' | 'comfortable'> label={t('density.aria')} value={density} onChange={setDensity} options={[
      { value: 'compact', label: t('density.compact') }, { value: 'comfortable', label: t('density.comfortable') },
    ]} /></div>
  </>;
}
