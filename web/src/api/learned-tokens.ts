/** Encoded preview of one training sample; conversations say which tokens the model learns. */
export interface EncodedSample { sample_id: string | null; text_preview: string; token_count: number; token_ids: number[]; learned?: boolean[]; learned_token_count?: number }

export function isConversation(sample: EncodedSample): boolean {
  return Array.isArray(sample.learned) && typeof sample.learned_token_count === 'number';
}

/** "60 tokens" for plain text; "60 tokens · learns 42 reply tokens (70%)" for a conversation. */
export function learnedSummary(sample: EncodedSample): string {
  const total = `${sample.token_count.toLocaleString()} tokens`;
  if (!isConversation(sample)) return total;
  const learned = sample.learned_token_count!;
  const share = sample.token_count ? Math.round(learned / sample.token_count * 100) : 0;
  return `${total} · learns ${learned.toLocaleString()} reply ${learned === 1 ? 'token' : 'tokens'} (${share}%)`;
}

export const CONVERSATION_NOTE = 'These are conversations, so the model learns only the assistant replies. System and user turns are context: they are read, never trained on.';
