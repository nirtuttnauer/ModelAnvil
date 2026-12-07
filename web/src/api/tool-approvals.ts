import { apiRequest } from './client.ts';

export type ApprovalDecision = 'approve' | 'always' | 'deny';
export interface AwaitingApproval { id: string; name: string; arguments: Record<string, unknown>; kind: 'mcp' | 'python' | 'plugin'; target: string | null }
export interface ApprovalRule { id: number; binding: string; tool_name: string; created_at: string }

export function answerToolCall(token: string, requestId: string, callId: string, decision: ApprovalDecision) {
  return apiRequest<{ decision: ApprovalDecision }>(`/api/v1/tools/jobs/${encodeURIComponent(requestId)}/approval/`, token,
    { method: 'POST', body: JSON.stringify({ call_id: callId, decision }) });
}

export function loadApprovalRules(token: string, signal?: AbortSignal) {
  return apiRequest<ApprovalRule[]>('/api/v1/tools/approval-rules/', token, { signal });
}

export function removeApprovalRule(token: string, id: number) {
  return apiRequest<void>(`/api/v1/tools/approval-rules/${id}/delete/`, token, { method: 'POST', body: '{}' });
}

/** A short, readable description of what the tool call will do, for the approval prompt. */
export function describeCall(call: AwaitingApproval, targetName?: string): string {
  if (call.kind === 'python') return 'Run Python code in the offline sandbox';
  if (call.kind === 'plugin') return `Run ${call.name} from the ${call.target ?? 'plugin'} plugin in the offline sandbox`;
  return `Call ${call.name}${targetName ? ` on ${targetName}` : ''}`;
}

export function ruleLabel(rule: ApprovalRule, targetNames: Record<string, string>): string {
  if (rule.binding === 'python') return 'Isolated Python';
  if (rule.binding.startsWith('plugin:')) return `${rule.tool_name} · ${rule.binding.slice(7)} plugin`;
  return `${rule.tool_name} · ${targetNames[rule.binding] || 'removed MCP target'}`;
}
