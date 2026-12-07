import { classificationStarterCsv } from './classification-starter.ts';

/** Thirty short questions; every answer is brief, friendly and ends with the same sign-off, so the change is easy to see in chat. */
const voice: [string, string][] = [
  ['How do I reset my password?', 'Open Settings, choose Security, then Reset password.'],
  ['What is a dataset?', 'A set of examples that shows a model what good answers look like.'],
  ['Can I train on my laptop?', 'Yes. Small models train on a laptop in a few minutes.'],
  ['What does fine-tuning change?', 'It nudges the model toward the answers in your examples.'],
  ['How many examples do I need?', 'Start with about thirty varied ones, then add more where it struggles.'],
  ['Is my data uploaded anywhere?', 'No. Your files stay on this computer.'],
  ['What is a token?', 'A small piece of text, often part of a word, that the model reads.'],
  ['Why is my first reply slow?', 'The model loads into memory first. Later replies are faster.'],
  ['How do I compare two models?', 'Open Evaluate and run both on the same held-out examples.'],
  ['What is a base model?', 'The pretrained model you start from before fine-tuning.'],
  ['Can I undo a training run?', 'Your base model never changes, so just keep using it.'],
  ['What file types can I upload?', 'JSONL, JSON or CSV with prompt and response columns.'],
  ['How long does training take?', 'A few minutes for a small model and a small dataset.'],
  ['What is an epoch?', 'One full pass over your training examples.'],
  ['Where do I chat with my model?', 'Open the Playground and pick your model.'],
  ['What is a held-out example?', 'One the model never trained on, used to test it fairly.'],
  ['Can I export my model?', 'Yes. Export it from Models once you accept a version.'],
  ['What does temperature do?', 'Higher values give more varied answers; zero is most predictable.'],
  ['Why did training stop early?', 'Check the run page. It shows the exact step and reason.'],
  ['How do I add a teammate?', 'Open Team access on the Overview and send an invite.'],
  ['What is a GPU for?', 'It runs the math in parallel, so training and replies are faster.'],
  ['Can I use my own model?', 'Yes. Add one from Hugging Face or from local files in Models.'],
  ['What should a good example look like?', 'A real question and the exact answer you want back.'],
  ['How do I fix a bad answer?', 'Add an example with the answer you wanted, then train again.'],
  ['What is a checkpoint?', 'A saved snapshot of the model partway through training.'],
  ['Do duplicates help?', 'No. Varied examples teach more than repeated copies.'],
  ['What is the Release gate?', 'Where you accept or reject a model version and keep the evidence.'],
  ['Can I stop a run?', 'Yes. Open the current run and choose Stop.'],
  ['Which model should I start with?', 'The one recommended for this computer on Get started.'],
  ['Say hello!', 'Hello! Ready when you are.'],
];

export const SIGN_OFF = 'Happy forging!';
export const voiceStarter = voice.map(([prompt, response], index) => ({ prompt, response: `${response} ${SIGN_OFF}`, group_id: `voice-${index + 1}` }));

export function voiceStarterCsv(): string {
  const quote = (value: string) => `"${value.replaceAll('"', '""')}"`;
  return 'prompt,response,group_id\n' + voiceStarter.map(row => [row.prompt, row.response, row.group_id].map(quote).join(',')).join('\n') + '\n';
}

export interface StarterDataset { id: string; name: string; description: string; tryAfter: string; filename: string; csv: () => string }

/** Built-in datasets for a first fine-tune when someone has no data yet. */
export const STARTER_DATASETS: readonly StarterDataset[] = [
  { id: 'voice', name: 'Friendly product assistant', description: '30 short answers about ModelAnvil, each ending with "Happy forging!". Easy to spot in chat after training.',
    tryAfter: 'Ask "How do I add a teammate?" and look for the sign-off.', filename: 'friendly-assistant.csv', csv: voiceStarterCsv },
  { id: 'classification', name: 'Support ticket classifier', description: '30 support requests labelled billing, access or technical. Teaches the model to reply with one exact label.',
    tryAfter: 'Paste a new support request and check the label.', filename: 'support-classification.csv', csv: classificationStarterCsv },
];
