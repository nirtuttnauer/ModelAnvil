# What we know about each language

A build trains a SmolLM2 model, which learned mostly from English text. This page records what has been measured for other languages. The app shows the same facts beside the build plan (`LANGUAGE_EVIDENCE` and `MESSAGE_ROOM` in `modelanvil/runners/model_spec.py`).

| Language | Build result | Messages that fit | Characters that fit |
| --- | --- | --- | --- |
| English | Little evidence: two builds did better (9 cases each), one did worse (4 cases) | 40 of 40 | about 410 |
| Hebrew | Not tested | 36 of 40 | about 80 |
| Spanish | Not tested | 37 of 40 | about 240 |
| German | Not tested | 36 of 40 | about 240 |

## The test messages

[`support-sorting.json`](language-evidence/support-sorting.json) holds 40 customer support messages, 10 for each of four labels (billing, delivery, technical, account). Each message has the same meaning and label in English, Hebrew, Spanish and German. They were written by an AI model for this project; no customer message was used.

**No fluent reader has checked them yet.** `checked_by` in the file stays empty for a language until someone has read all 40 messages and agreed with their meaning and label. Until then, do not use them as a score for that language.

## How much text fits

Training allows 128 tokens for one example. The model's own wrapping takes 32 of them and the longest label takes 2. The rest is for the message. An example that is too long is refused, never cut, so one long message stops the build at the training step.

The same message takes about 3.8 times as many tokens in Hebrew as in English, 1.8 times in Spanish and 2.0 times in German. Characters that fit are averages over these messages, rounded down; a message full of rare words or numbers can need more room.

The full counts are in [`token-counts.json`](language-evidence/token-counts.json). To repeat them with the tokenizer of the model that is trained:

```
python scripts/measure_language_tokens.py path/to/SmolLM2-1.7B-Instruct/tokenizer.json
```

The recorded counts used the vocabulary and merges inside the published SmolLM2-135M-Instruct GGUF file, and the GGUF runtime gave the same total for every language. The 135M and 1.7B models share one tokenizer file: `hf_runtime.py` pins the same SHA-256 for both.

## Still to do

1. A fluent reader checks each language.
2. One build in each language on the same Mac, scored on these messages with the shared rule for better, worse and can't tell. Failed builds and builds with too few cases are reported too.
3. The levels above change only from those results.
