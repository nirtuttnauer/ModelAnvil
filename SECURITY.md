# Security policy

Found a way to misuse ModelAnvil? Please tell us privately, so that a fix can reach people before the details do.

**[Report a security problem](https://github.com/nirtuttnauer/ModelAnvil/security/advisories/new)**

The form is private. Only the maintainer, and people you both add, can read it. You need a free GitHub account.

If the form does not open, [open a public issue](https://github.com/nirtuttnauer/ModelAnvil/issues/new/choose) that says only "I have a security report". Leave the details out, and the maintainer will open a private place for them.

## What to include

- What someone could do, and what they would need first, such as an account, a role or the same network.
- The version (Settings > About, or `anvil version`) and how you run it: desktop app, Docker Compose, your own server or from source.
- The steps, with made-up data. A short script or picture helps.

Never send real passwords, API keys, private examples or another person's data. If a key was exposed, replace it first.

## Which versions get fixes

| Version | Security fixes |
| --- | --- |
| The [latest release](https://github.com/nirtuttnauer/ModelAnvil/releases/latest) | Yes, in a new release |
| The `main` branch | Yes |
| Anything older | No. Please update to the latest release |

## What happens next

One person looks after ModelAnvil, so these are times that person can keep:

- **Within 7 days:** a first answer from a person.
- **Within 14 days:** whether we can reproduce it, how serious we think it is, and what we plan.
- **At least every 30 days after that:** an update, until it is fixed or closed with a reason.

We aim to fix serious problems within 90 days, and sooner when people are at risk. Please keep the details private until a fix is out, or until we agree on another date. We will publish an advisory for problems that affect a release and name you in it if you want.

ModelAnvil is a free project and does not pay for reports.

## In scope

- The code in this repository: the server, the web app, the desktop app and its updates, the `anvil` command, the MCP server, and the Docker and Compose files.
- Reading or changing another workspace's or project's data, or doing something your role does not allow.
- Running code on somebody's computer through a file, model, dataset, plugin, web page or connected server they did not expect to run code.
- Secrets that leak into logs, exports, diagnostics or API answers.
- Data that leaves the computer in a way the [private data policy](docs/engineering/private-data-policy.md) does not describe.
- The release files and how they are built and signed.

## Out of scope

- Problems in other projects, such as Python or npm packages. Report them there, and tell us if ModelAnvil makes them worse.
- What an administrator or the computer's owner can already do on their own installation, such as installing a plugin that runs code.
- A development setup that somebody put on a public network. It is made for one computer.
- What a model says, such as wrong or rude answers. Please use a [normal issue](https://github.com/nirtuttnauer/ModelAnvil/issues/new/choose).
- Scanner results with no way to misuse them.

## Testing safely

Test only an installation you run yourself, with made-up data. Do not:

- touch other people's installations, accounts or data
- overload a service, send spam or trick people
- open pull requests, workflow runs or releases in this repository to test an attack
- keep access or data you did not need to show the problem

If you follow these rules and report in good faith, we will treat your work as welcome research and will not take legal action over it. We cannot speak for other companies, such as GitHub or a model provider.
