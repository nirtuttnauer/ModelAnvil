# Head-to-head benchmark: small specialist vs large prompted model

**Status: experimental, off by default** (`MODELANVIL_EXPERIMENTAL_HEAD_TO_HEAD=1`). Nothing in the product UI claims a result from this benchmark.

**Round 1 result (2026-12-11): no claim yet.** The small side is measured: 91.8% accuracy on the sealed Banking77 test set (95% CI 90.8–92.8%). The large side has not been run, because the benchmark container had no API key. Until it runs on the same 3,080 messages, there is no comparison to report.

## The question

Can a small model trained for one narrow job beat a large general model on that job, on a blind test set, while running offline on a laptop for a tiny fraction of the cost? The harness exists to answer that honestly, including when the answer is no.

## Task: banking intent routing

| | |
| --- | --- |
| Data | [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (Casanueva et al., 2020), CC-BY-4.0 |
| Job | Route one online-banking customer message to exactly one of 77 intents |
| Size | 10,003 training messages, 3,080 test messages |
| Pins | sha256 of both files in `modelanvil/head_to_head/pins.json`; a changed file is refused |
| Overlap | 25 test messages also appear verbatim (after normalizing) in the training file; reports show accuracy with and without them |

Why this task: many fine-grained labels that differ in small ways (`card_arrival` vs `card_delivery_estimate`), short inputs, and a fixed public test set anyone can rerun. Prompted large models find this kind of task hard, because they must hold 77 near-synonym labels in mind at once.

## Protocol

1. **Sealed test set.** Contestants receive message ids and texts only. Labels are read by the scorer alone, after predictions are written.
2. **Commit, then reveal.** Every prediction file carries a sha256 over its (id, label) pairs. The scorer refuses a file whose predictions no longer match it.
3. **Tuning uses dev only.** The specialist picks its epoch count on a stratified 10% dev split of the training file, then refits on all training messages. The large model's prompt (examples per label) is chosen with `--split dev` on the same dev split. Note that the specialist has seen the dev messages after its refit, so its dev score means nothing.
4. **Fair prompt for the large model.** A system prompt with the task description, all 77 intent names, and N training examples per intent (default 2, so 154 examples), temperature 0, prompt caching on. Replies are mapped to a label by exact name first, then by the shared free-text matcher. A reply that names no label, or a failed call, counts as wrong and is counted in the report.
5. **One look at test.** Each contestant is scored on the full test set once per round. Rounds are numbered and their reports are committed under `docs/engineering/head-to-head/`.
6. **Score what matters.** Accuracy with a bootstrap 95% interval, macro F1, an exact McNemar test on the paired right/wrong answers, median and p95 latency, cost per 1,000 answers from the provider's token prices, whether it runs offline, and model size.

**What counts as a win:** the specialist's accuracy is higher on all 3,080 test messages and the McNemar p-value is below 0.05, against the large model's best prompt chosen on dev.

## Contestants

**Small: the ModelAnvil specialist.** Hashed word, word-pair and character 3–5-gram features, a mean-pooled 96-dimension embedding bag, dropout and a linear layer over the 77 intents. It is trained from scratch, because the benchmark container cannot download pretrained weights. It has 25.2M parameters (almost all of them the hash table) and is 101 MB in float32. It trains in about 40 seconds on 4 CPU threads, answers in 0.1 ms on 1 thread, and retraining it gives bit-for-bit the same predictions (commit `bd9cf73a5ddc`).

It is a classifier, not a generative language model. The plan's specialists are 100M–500M pretrained models fine-tuned in ModelAnvil; this one is the floor such a model has to beat.

**Large: a frontier model behind an API.** `--contestant anthropic --model <id>` calls the Messages API with `ANTHROPIC_API_KEY`. `--contestant claude-cli --model <id>` runs `claude -p` once per message on a machine signed in to Claude Code, with the same system prompt, no tools and an empty working folder; its cost column is the API-equivalent cost Claude Code reports, and its latency includes starting the command. `--contestant chat --endpoint <…/chat/completions>` calls any OpenAI-compatible endpoint, such as a local model in LM Studio or a model served by ModelAnvil itself.

## Round 1 results

| Contestant | Accuracy (95% CI) | Clean accuracy | Macro F1 | p50 latency | Cost / 1,000 | Offline | Size |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| ModelAnvil specialist | 91.8% (90.8–92.8%) | 91.8% | 0.918 | 0.1 ms (1 CPU thread) | $0 | yes | 25.2M params, 101 MB |
| Large model | not run yet | | | | | | |

Full report: [round-1/report.md](head-to-head/round-1/report.md) and [report.json](head-to-head/round-1/report.json).

### Context from published work, not comparable

These numbers come from other people's setups and older models. They are here to show where the bar sits, not as the other side of this benchmark.

| Model | Setting | Banking77 micro-F1 | Source |
| --- | --- | ---: | --- |
| GPT-4 (2023) | 3 hand-picked examples per intent, in context | 83.1 | [Loukas et al., 2023](https://arxiv.org/abs/2308.14634) |
| MPNet, pretrained then fine-tuned | All 10,003 training messages | 94.0 | same paper |

So the specialist sits above a 2023 frontier model's in-context score and below a pretrained encoder fine-tuned on the same data. Today's frontier models are likely much stronger than 2023's, and Banking77 has been public since 2020, so it may be in their pretraining data. Both of those favour the large side.

## Honest caveats

- The test set is public. A large model may have memorized parts of it, and nothing here can detect that. A private test set written after the model's training cutoff would remove this doubt.
- The specialist's dev split selected 6 epochs from a short sweep of learning rate and width, all scored on dev. A 6.3M-parameter variant (2^16 buckets) scored 92.5% on dev against 92.9% for the chosen one; it was not scored on test.
- Latency for the specialist is measured on the benchmark container's x86_64 CPU, one message at a time. Latency for an API model includes the network.
- 25M parameters overstates the model: most hash buckets are unused, and float16 or a smaller table would shrink the file without changing what it knows.

## Next rounds

1. **Run the large side.** Choose examples per intent (0, 2, 5) on dev, then score the best prompt once on test, with the provider's current prices.
2. **A pretrained small base.** Fine-tune a 100M–500M pretrained model with ModelAnvil's training pipeline on a machine that can download weights. The full-data fine-tuned encoder above shows the headroom (about 94%).
3. **A private test set.** Write fresh banking messages after the large model's cutoff, labelled by two people, to rule out memorization.
4. **More tasks.** The plan calls for ten. Each one is a new entry in `modelanvil/head_to_head/tasks.py`.

## Rerun it

```bash
pip install torch            # CPU wheel is enough
export MODELANVIL_EXPERIMENTAL_HEAD_TO_HEAD=1
python -m modelanvil.head_to_head train --out runs/specialist
python -m modelanvil.head_to_head predict --contestant specialist --model-dir runs/specialist \
    --name "ModelAnvil specialist" --out runs/specialist.jsonl

# Large side: pick the prompt on dev first, then one run on test.
export ANTHROPIC_API_KEY=...
python -m modelanvil.head_to_head predict --contestant anthropic --model <model-id> --shots 2 \
    --split dev --out runs/large-dev-2shot.jsonl
python -m modelanvil.head_to_head score runs/large-dev-2shot.jsonl --split dev --out runs/dev-2shot.json
python -m modelanvil.head_to_head predict --contestant anthropic --model <model-id> --shots 2 \
    --name "Large model" --out runs/large.jsonl

# Or, signed in to Claude Code instead of an API key:
python -m modelanvil.head_to_head predict --contestant claude-cli --model <model-id> --shots 2 \
    --concurrency 4 --name "Large model" --out runs/large.jsonl

python -m modelanvil.head_to_head score runs/specialist.jsonl runs/large.jsonl \
    --price "Large model=<input>,<output>,<cache read>,<cache write>" --out runs/report.json
```

`--limit 300` scores a fixed random subset for a cheap pilot; pilots never count as a round.
