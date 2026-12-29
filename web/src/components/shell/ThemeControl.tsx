import { useEffect, useState } from 'react';
import { Monitor, Moon, Sparkles, Sun, Volume2, VolumeX } from 'lucide-react';
import { setFunPref, useFun } from '../delight/useFun';
import { SegmentedControl } from '../primitives';
import { t } from '../../i18n';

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
    <div className="theme-control"><span>{t('theme.label')}</span><SegmentedControl<Theme> label={t('theme.aria')} value={theme} onChange={setTheme} options={[
      { value: 'light', label: <><Sun size={14} aria-hidden="true" />{t('theme.light')}</> },
      { value: 'dark', label: <><Moon size={14} aria-hidden="true" />{t('theme.dark')}</> },
      { value: 'system', label: <><Monitor size={14} aria-hidden="true" />{t('theme.system')}</> },
    ]} /></div>
    <div className="theme-control"><span>{t('density.label')}</span><SegmentedControl<'compact' | 'comfortable'> label={t('density.aria')} value={density} onChange={setDensity} options={[
      { value: 'compact', label: t('density.compact') }, { value: 'comfortable', label: t('density.comfortable') },
    ]} /></div>
    <FunControl />
  </>;
}

/** Celebrations, milestones and playful copy. Sounds stay off until someone turns them on. */
function FunControl() {
  const { fun, sounds } = useFun();
  return <>
    <div className="theme-control"><span>{t('look.fun')}</span><SegmentedControl<'on' | 'off'> label={t('look.fun')} value={fun ? 'on' : 'off'} onChange={value => setFunPref('fun', value === 'on')} options={[
      { value: 'on', label: <><Sparkles size={14} aria-hidden="true" />{t('look.on')}</> }, { value: 'off', label: t('look.off') },
    ]} /></div>
    <div className="theme-control"><span>{t('look.sounds')}</span><SegmentedControl<'on' | 'off'> label={t('look.soundsAria')} value={sounds ? 'on' : 'off'} onChange={value => setFunPref('sounds', value === 'on')} options={[
      { value: 'on', label: <><Volume2 size={14} aria-hidden="true" />{t('look.on')}</>, disabled: !fun }, { value: 'off', label: <><VolumeX size={14} aria-hidden="true" />{t('look.off')}</> },
    ]} /></div>
  </>;
}
