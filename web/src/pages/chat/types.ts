import type { Timing } from '../../api/generation-stats';
import type { BuiltVersionName } from '../../api/model-names';
import type { ChatMessage, TokenUsage } from '../../api/inference';

export type ReplyRating = 'up' | 'down';
export interface Conversation { conversation_id: string; title: string; revision_no: number; messages: ChatMessage[]; reply_ratings?: { message_index: number; rating: ReplyRating }[]; configuration: Record<string, unknown> }
export interface Answer { model: string; text: string; usage: TokenUsage | null; seconds: number; status: string; timing?: Timing; requestId?: string; error?: string; role?: 'base' | 'trained'; name?: string }
export interface Comparison { review_campaign_id?: string | null; comparison_id: string; conversation_id: string; messages: ChatMessage[]; vote: string; created_at: string;
  sides: { label: string; text: string; model?: string; role?: 'base' | 'trained'; name?: string; built_version?: BuiltVersionName | null; usage?: TokenUsage; elapsed_seconds?: number; configuration?: Record<string, unknown> }[] }
