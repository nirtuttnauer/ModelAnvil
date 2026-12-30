// Every page of the web app, grouped by the areas of the navigation rail.
// `story` renders a Storybook screen story with its demo data; `hash` opens a route from the Overview story;
// `play` waits for the story's play function, which clicks through a flow; `steps` are clicks (by accessible name) taken before the screenshot, for tabs and dialogs.
// Add a page here when the app gains one; `npm run page-gallery` picks it up.
export const areas = [
  { area: 'Start', pages: [
    { key: 'get-started', name: 'Get started', hash: '#get-started' },
    { key: 'overview', name: 'Home', story: 'modelanvil-screens--overview', route: '#overview' },
  ] },
  { area: 'Train a small model', pages: [
    { key: 'models-discover', name: 'Models · Discover', story: 'modelanvil-screens--models', route: '#models', steps: [{ role: 'tab', name: /Discover/ }] },
    { key: 'models-mine', name: 'Models · My models', story: 'modelanvil-screens--models', route: '#models', steps: [{ role: 'tab', name: /My models/ }] },
    { key: 'datasets', name: 'Data', story: 'modelanvil-screens--datasets', route: '#datasets' },
    { key: 'training', name: 'Fine-tune', story: 'modelanvil-screens--training', route: '#training' },
    { key: 'run-detail', name: 'Training run', story: 'modelanvil-screens--run-detail', route: '#runs' },
    { key: 'evaluation', name: 'Evaluate', story: 'modelanvil-screens--evaluation', route: '#evaluation' },
    { key: 'inbox', name: 'Inbox', hash: '#inbox', route: '#inbox' },
    { key: 'releases', name: 'Release gate', story: 'modelanvil-screens--releases', route: '#releases' },
  ] },
  { area: 'Playground', pages: [
    { key: 'chat', name: 'Playground · Chat', hash: '#chat', route: '#chat' },
    { key: 'chat-compare', name: 'Playground · Base vs trained', hash: '#chat', route: '#chat', steps: [{ role: 'button', name: 'Base vs trained' }] },
    { key: 'chat-tools', name: 'Playground · Tools', story: 'modelanvil-screens--tools-chat', play: true, route: '#chat' },
    { key: 'chat-research', name: 'Playground · Documents & research', story: 'modelanvil-screens--research-chat', play: true, route: '#chat' },
  ] },
  { area: 'Data', pages: [
    { key: 'label', name: 'Label', story: 'modelanvil-screens--label', route: '#label' },
    { key: 'label-room', name: 'Label · A room', story: 'modelanvil-screens--label-room', route: '#label' },
    { key: 'annotation', name: 'Annotation', story: 'modelanvil-screens--annotation', route: '#annotation' },
    { key: 'dataset-bank', name: 'Dataset Bank', story: 'modelanvil-screens--dataset-bank', route: '#dataset-bank' },
    { key: 'recipes', name: 'Recipes', story: 'modelanvil-screens--recipes', route: '#recipes' },
  ] },
  { area: 'Develop', pages: [
    { key: 'audio', name: 'Audio', story: 'modelanvil-screens--audio', play: true, route: '#audio' },
    { key: 'specialists', name: 'Specialists', story: 'modelanvil-screens--specialists', route: '#specialists' },
    { key: 'alignment', name: 'Alignment', story: 'modelanvil-screens--alignment', route: '#alignment' },
  ] },
  { area: 'Context', pages: [
    { key: 'rag', name: 'Retrieval workbench', story: 'modelanvil-screens--rag-authoring', play: true, route: '#rag' },
    { key: 'context-lab', name: 'Context Lab', story: 'modelanvil-screens--context-authoring', play: true, route: '#context-lab' },
  ] },
  { area: 'Operations', pages: [
    { key: 'workflows', name: 'Workflows', story: 'modelanvil-screens--workflows', route: '#workflows' },
    { key: 'logs', name: 'Logs & metrics · Logs', story: 'modelanvil-screens--observability', route: '#observability' },
    { key: 'inference-metrics', name: 'Logs & metrics · Inference', story: 'modelanvil-screens--observability-inference', route: '#observability' },
    { key: 'timeline', name: 'Logs & metrics · Job timeline', story: 'modelanvil-screens--observability-timeline', route: '#observability' },
    { key: 'infrastructure', name: 'Infrastructure', story: 'modelanvil-screens--infrastructure', route: '#infrastructure' },
    { key: 'budgets', name: 'Budgets', story: 'modelanvil-screens--budgets', route: '#budgets' },
    { key: 'plugins', name: 'Plugins', hash: '#plugins', route: '#plugins' },
    { key: 'audit', name: 'Audit log', story: 'modelanvil-screens--audit', route: '#audit' },
  ] },
  { area: 'Settings', pages: [
    { key: 'connect-agents', name: 'Connect agents', hash: '#settings/agents', route: '#settings', dialog: true },
    { key: 'mcp-servers', name: 'MCP servers for chat', hash: '#settings/agents', route: '#settings', dialog: true, steps: [{ role: 'tab', name: 'MCP servers for chat' }] },
  ] },
];
