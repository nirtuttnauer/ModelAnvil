import type { ReactNode } from 'react';
import { ArchiveRestore, Bot, HardDrive, Keyboard, KeyRound, LogOut, Plug, RefreshCw, Settings2 } from 'lucide-react';
import { Button } from '../ui';
import { Menu, MenuSection } from '../primitives';
import { ThemeControl } from './ThemeControl';
import { BuildNotices } from './BuildNotices';
import { AdvancedToolsSwitch } from './AdvancedTools';
import { t } from '../../i18n';
import { LanguageControl } from './LanguageControl';

type OrganizationOption = { tenant_id: string; name: string };

/** Header settings menu: appearance, organization scope, workspace actions, API status and build identity. */
export function SettingsMenu({ token, tenantName, organizations, currentOrganization, organizationDisabled, onSelectOrganization, onRefresh, isSession, connectionBusy, onConnection, onSignOut, apiStatus, onWorkspaceSettings, onConnectApps, onConnectAgents, onBackup, onFiles, onConnectionKey, onShortcuts, about }: {
  token: string; tenantName: string; organizations: OrganizationOption[]; currentOrganization: OrganizationOption | null; organizationDisabled: boolean;
  onSelectOrganization(id: string): void; onRefresh(): void; isSession: boolean; connectionBusy: boolean; onConnection(): void; onSignOut(): void;
  apiStatus: string; onWorkspaceSettings(): void; onConnectApps?(): void; onConnectAgents?(): void; onBackup?(): void; onFiles?(): void; onConnectionKey?(): void; onShortcuts?(): void; about: ReactNode;
}) {
  const statusText = apiStatus === 'API unavailable' ? t('shell.apiUnavailable') : apiStatus === 'Checking API' ? t('shell.apiChecking') : apiStatus === 'API connected' ? t('shell.apiConnected') : apiStatus;
  const statusClass = apiStatus === 'API unavailable' ? 'offline' : apiStatus === 'Checking API' ? 'checking' : '';
  return <Menu label={t('settings.label')} icon={<Settings2 size={18} aria-hidden="true" />} className="settings-menu">
    <MenuSection label={t('settings.appearance')}><ThemeControl /><LanguageControl /><AdvancedToolsSwitch /><BuildNotices token={token} /></MenuSection>
    <MenuSection label={t('settings.organization')}>
      <select aria-label={t('settings.organization')} value={currentOrganization?.tenant_id || ''} disabled={organizationDisabled} onChange={event => onSelectOrganization(event.target.value)}>
        {!currentOrganization && <option value="" disabled>{tenantName}</option>}
        {organizations.map(organization => <option key={organization.tenant_id} value={organization.tenant_id}>{organization.name}</option>)}
        <option value="connect-organization">{t('settings.connectOrganization')}</option>
      </select>
    </MenuSection>
    <MenuSection label={t('settings.workspace')}>
      <Button type="button" variant="quiet" onClick={onRefresh}><RefreshCw size={16} aria-hidden="true" />{t('settings.refresh')}</Button>
      <Button type="button" variant="quiet" onClick={onWorkspaceSettings}><Settings2 size={16} aria-hidden="true" />{t('settings.workspaceSettings')}</Button>
      {onBackup && <Button type="button" variant="quiet" onClick={onBackup}><ArchiveRestore size={16} aria-hidden="true" />{t('backup.title')}</Button>}
      {onFiles && <Button type="button" variant="quiet" onClick={onFiles}><HardDrive size={16} aria-hidden="true" />{t('files.title')}</Button>}
      {onConnectionKey && <Button type="button" variant="quiet" onClick={onConnectionKey}><KeyRound size={16} aria-hidden="true" />{t('key.title')}</Button>}
      {onConnectApps && <Button type="button" variant="quiet" onClick={onConnectApps}><Plug size={16} aria-hidden="true" />{t('settings.connectApps')}</Button>}
      {onConnectAgents && <Button type="button" variant="quiet" onClick={onConnectAgents}><Bot size={16} aria-hidden="true" />{t('settings.connectAgents')}</Button>}
      {onShortcuts && <Button type="button" variant="quiet" onClick={onShortcuts}><Keyboard size={16} aria-hidden="true" />{t('settings.shortcuts')}</Button>}
      {isSession
        ? <Button type="button" variant="quiet" disabled={connectionBusy} onClick={onSignOut}><LogOut size={16} aria-hidden="true" />{t('settings.signOut')}</Button>
        : <>
          <Button type="button" variant="quiet" disabled={connectionBusy} onClick={onConnection}><KeyRound size={16} aria-hidden="true" />{t('settings.connection')}</Button>
          <Button type="button" variant="quiet" disabled={connectionBusy} onClick={onSignOut}><LogOut size={16} aria-hidden="true" />{t('settings.disconnect')}</Button>
        </>}
      <p className="settings-status"><span className={`status-dot ${statusClass}`} aria-hidden="true" />{statusText}</p>
    </MenuSection>
    <MenuSection label={t('settings.about')}>{about}</MenuSection>
  </Menu>;
}
