# What we know about each language

A build trains a SmolLM2 model, which learned mostly from English text. This page records what has been measured for other languages. The app shows the same facts beside the build plan (`LANGUAGE_EVIDENCE` and `message_room` in `modelanvil/runners/model_spec.py`).

| Language | Build result | Messages that fit | Characters that fit |
| --- | --- | --- | --- |
| English | Little evidence: three builds did better (9 cases each), one did worse (4 cases) | 40 of 40 | about 410 |
| Hebrew | Not tested: the one build stopped before training | 36 of 40 | about 80 |
| Spanish | Not tested: one build did better, on messages no fluent reader has checked | 37 of 40 | about 240 |
| German | Not tested: one build did better, on messages no fluent reader has checked | 36 of 40 | about 240 |

## The test messages

[`support-sorting.json`](language-evidence/support-sorting.json) holds 40 customer support messages, 10 for each of four labels (billing, delivery, technical, account). Each message has the same meaning and label in English, Hebrew, Spanish and German. They were written by an AI model for this project; no customer message was used.

**No fluent reader has checked them yet.** `checked_by` in the file stays empty for a language until someone has read all 40 messages and agreed with their meaning and label. Until then, do not use them as a score for that language.

## How much text fits

Training allows 128 tokens for one example, and up to 512 on an Apple Mac with enough memory ([Longer examples](guided-fine-tuning.md#longer-examples)). The builds on this page were made with 128. The model's own wrapping takes 32 of them and the longest label takes 2. The rest is for the message. An example that is too long is never cut. A build leaves it out, or asks the teacher model for a shorter one.

The same message takes about 3.8 times as many tokens in Hebrew as in English, 1.8 times in Spanish and 2.0 times in German. Characters that fit are averages over these messages, rounded down; a message full of rare words or numbers can need more room.

The full counts are in [`token-counts.json`](language-evidence/token-counts.json). To repeat them with the tokenizer of the model that is trained:

```
python scripts/measure_language_tokens.py path/to/SmolLM2-1.7B-Instruct/tokenizer.json
```

The recorded counts used the vocabulary and merges inside the published SmolLM2-135M-Instruct GGUF file, and the GGUF runtime gave the same total for every language. The 135M and 1.7B models share one tokenizer file: `hf_runtime.py` pins the same SHA-256 for both.

## One build in each language

On 27 and 28 December 2026 the same description was built once in each language on the same Mac, with 48 examples each. The finished models (the English one at step 70 of 210, which the app picked as its best, the other two at step 210) then sorted the 40 test messages above, and so did their base model, SmolLM2-1.7B.

**These results are provisional.** No fluent reader has checked the messages, and one build per language says little about the next one.

| | English | Spanish | German | Hebrew |
| --- | --- | --- | --- | --- |
| Result | Finished | Finished | Finished | Stopped before training |
| Examples kept | 47 of 48 | 48 of 48 | 48 of 48 | 48 of 48 |
| Examples over 128 tokens | 0 | 0 | 0 | 41 |
| 40 messages: trained model right | 37 | 33 | 31 | Not run |
| 40 messages: base model right | 10 | 12 | 12 | Not run |
| Right only with the trained model / only with the base model | 29 / 2 | 22 / 1 | 24 / 5 | Not run |
| Shared rule on the 40 messages | Better | Better | Better | No result |
| The build's own blind test: trained / base | 9 / 0 of 9 | 10 / 2 of 10 | 8 / 3 of 10 | Not reached |
| Shared rule on the build's own test | Too few cases | Too few cases | Too few cases | No result |
| Minutes to build and to score | 12.3 + 0.7 | 17.2 + 0.5 | 14.3 + 0.5 | 12.8 until it stopped |
| Peak memory of ModelAnvil | 11.55 GB | 10.25 GB | 11.87 GB | 1.0 GB, no training |

Every answer to the 40 messages is in [`build-answers.json`](language-evidence/build-answers.json), and a test counts the scores in this table again from it.

The shared rule calls a model better or worse only with at least 30 cases and a difference that is unlikely to be chance (`modelanvil/core/decision_report.py`).

- **Hebrew** wrote its 48 examples, and training then refused them: 41 were over 128 tokens, 32 of those among the 38 meant for training. The longest of those was 281. Nothing was shortened or left out to make it pass. An earlier Hebrew build was cancelled when the disk ran low, with 36 examples written, and 33 of those were over the limit too.
- **German** was weakest on technical messages, with 5 of 10 right. The other three labels had 8 or 9 of 10.
- **Spanish** was built twice. The first build wrote its examples but could not start training, because a cancelled run still held the training slot. The results are from the second build, with newly written examples.
- English ran on commit `3feb6ef1`. The other three ran on the same commit plus the `modelanvil/` files of `6b9facc`, which write fewer temporary model copies to the disk.

## Still to do

1. A fluent reader checks each language. A corrected label only needs the scores to be counted again, from the saved answers.
2. Hebrew needs more room for each example before a build can finish.
3. The levels above change only when the messages have been checked.
