# Terms of the models that write examples

Before a build starts, ModelAnvil shows what is known about the terms of every model that could write its examples: the license, whether what it receives may be used to train it, and whether its terms limit training another model on its answers. The same record is saved with the build's data and shown in the [model passport](model-passport.md).

This is information, not legal advice. It does not allow or refuse anything.

## The rules

- **A name proves nothing.** The list in `modelanvil/runners/model_terms.py` (`REVIEWED`) is the only place that says a model's weights are published. Model names are used only to pick which of OpenCode's hundreds of models are worth offering.
- **Not on the list means unknown.** Unknown is shown as unknown, never as "no limits".
- **Every entry has an address and a day**, from an official page: the maker's license, the maker's model card, or the service's own page. News and blogs by others do not count. When the official pages do not answer a question, the answer is `unknown`.
- **The service's terms come on top of the license.** An open license on the weights does not lift the terms of the company that runs the model for you.
- **A changed answer is flagged.** When OpenCode's list now says something else about open weights than the page that was read, the entry stops counting and the model shows "Terms may have changed". It stays on the list.

## What was read

Read on 27 December 2026. Pages were read through a web reader that may keep a copy for some days or weeks, so a change shortly before that day can be missing.

| Page | What it says |
|---|---|
| [OpenCode terms of service](https://opencode.ai/legal/terms-of-service), effective 25 November 2026 | The person owns the answers. Using them "to develop artificial intelligence models that compete with the Services or any Third Party Models" is not allowed. What unpaid accounts send may be used to improve the service |
| [OpenCode Zen](https://opencode.ai/docs/zen), privacy section | Providers of the paid models on the list do not train on what they are sent. Several free models may |
| [OpenCode Go](https://opencode.ai/docs/go) | Says how long requests are kept. It does not answer for each model whether it is trained on, so that is `unknown` |
| License of each model | Linked from its entry. None of those read has a clause about training another model on its answers. Some limit commercial use or large businesses |

Other connected providers are `unknown`, because nobody has read their terms. A model on this computer goes by the license recorded when it was added: Apache 2.0 and MIT were read, every other license is shown by name with its limits unknown. The screens say that this license is the one recorded, because nobody checked that it is really the model's.

## Checking a model

1. Open the official license or model card, and the page of the service that runs it.
2. Add or change the entry in `REVIEWED`: license name, address, whether the weights are published, and `checked_on`. Leave `open` as `unknown` when the published weights are not exactly the model on offer.
3. Run `manage.py test modelanvil.runners.test_model_terms modelanvil.runners.test_opencode_key`.

What should happen when a teacher's terms are unknown or limit training is not decided here. Until it is, the person sees the answer and chooses.
