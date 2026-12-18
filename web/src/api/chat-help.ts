/** What the Playground help panel says, chosen from the selected model's kind. No React. */

export interface HelpTopic { id: string; title: string; body: string }

/**
 * Base completion models continue text; chat models follow turns. The topics keep the
 * distinction explicit instead of telling everyone to "write a good prompt".
 */
export function helpTopics(model: { chat_template?: string; format?: string } | undefined): HelpTopic[] {
  const base = !!model && model.format !== 'external' && model.format !== 'vision' && !model.chat_template?.trim();
  if (!model) {
    return [{ id: 'choose', title: 'Choose a model', body: 'Pick a model above. Imported snapshots, trained candidates and deployed models all appear in the list.' }];
  }
  if (base) {
    return [
      { id: 'continue', title: 'Give it a running start', body: 'This model continues text. Send the beginning of a passage - a sentence, a heading, or code - and it writes what comes next.' },
      { id: 'plain', title: 'One prompt per turn', body: 'Plain formatting sends only your latest message, without a system prompt, because the model has no chat template.' },
      { id: 'sample', title: 'Sampling, not greedy', body: 'It starts at temperature 0.7. Greedy decoding on a base model tends to repeat one phrase forever.' },
    ];
  }
  return [
    { id: 'chat', title: 'It follows the conversation', body: 'This model has a chat template: system, user and assistant turns are formatted for it, and earlier messages stay in context.' },
    { id: 'compare', title: 'Compare base and trained', body: 'Use Compare with, or the Base vs trained tab, to send one prompt to both and see what fine-tuning changed.' },
    { id: 'save', title: 'Keep what works', body: 'Save a good reply as a training example; Fine-tune offers every saved example as a ready-made file.' },
  ];
}
