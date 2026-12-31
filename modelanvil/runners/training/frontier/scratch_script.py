"""Standalone, inspectable torchrun recipe included with supported scratch plans."""
from __future__ import annotations

import json
import shlex

from modelanvil.runners.training.frontier.planner import POST_DEFAULTS
from modelanvil.runners.training.frontier.submission import trainer_arguments, trainer_supports_plan


def scratch_script(plan: dict) -> tuple[str | None, list[str]]:
    supported, reasons = trainer_supports_plan(plan)
    if not supported:
        return None, reasons
    if plan["training"]["zero_stage"] != 3:
        return None, ["The complete scratch workflow needs a pure FSDP2 layout (ZeRO stage 3)."]
    architecture = plan["model"]["architecture_config"]
    vocab_size = int(architecture["vocab_size"])
    if vocab_size < 260:
        return None, ["Byte-level BPE requires at least 260 tokens."]
    nodes, workers = int(plan["cluster"]["nodes"]), int(plan["cluster"]["gpus_per_node"])
    command = shlex.join(trainer_arguments(plan))
    post = {**POST_DEFAULTS, **(plan["training"].get("post_training") or {})}
    post_command = shlex.join([
        "--sft-epochs", str(post["sft_epochs"]), "--dpo-epochs", str(post["dpo_epochs"]),
        "--sft-learning-rate", repr(float(post["sft_learning_rate"])),
        "--dpo-learning-rate", repr(float(post["dpo_learning_rate"])),
        "--beta", repr(float(post["beta"])), "--batch-size", str(post["batch_size"]),
    ])
    # Only canonical JSON on one line inside a literal heredoc. No user-supplied
    # plan names, runner templates, file names or credentials enter shell syntax.
    model_json = json.dumps(architecture, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return f'''#!/usr/bin/env bash
# ModelAnvil scratch model. Run from the checkout with requirements.gpu.txt installed.
# Start with "bash $0 inspect". This creates no cloud resources.
# demo NEW_DIR    (separate tiny MoE, two CPU workers, synthetic text, 500 steps + post-training)
# prepare SAMPLE.txt DOCUMENTS.jsonl CORPUS_DIR    (once, on a shared filesystem)
# train CORPUS_DIR/manifest.json RUN_DIR [--stop-after 10]
# train CORPUS_DIR/manifest.json RUN_DIR --resume RUN_DIR/checkpoint
# posttrain RUN_DIR/checkpoint DATA_DIR POST_DIR [--until sft] [--resume] [--eval-generate-tokens 32]
# generate CHECKPOINT_DIR "Your prompt" [--max-new-tokens 32] [--raw] [--chat] [--system TEXT]
# Post-trained checkpoints use chat mode automatically. Train and run on {nodes} nodes with {workers} workers per node.
set -euo pipefail
python_bin="${{PYTHON:-python}}"
action="${{1:-inspect}}"
if (( $# )); then shift; fi
work="$(mktemp -d)"
trap 'rm -f "$work/model.json" "$work/tokenizer.json" && rmdir "$work"' EXIT
cat >"$work/model.json" <<'MODEL_CONFIG'
{model_json}
MODEL_CONFIG
case "$action" in
  inspect)
    "$python_bin" scripts/frontier_distributed_pretrain.py --inspect --model-config "$work/model.json" --world-size {nodes * workers}
    exit 0 ;;
  demo)
    "$python_bin" scripts/demo_frontier_scratch.py "$@"
    exit 0 ;;
  prepare)
    if (( $# != 3 )); then echo "Expected SAMPLE.txt DOCUMENTS.jsonl CORPUS_DIR" >&2; exit 2; fi
    "$python_bin" scripts/train_frontier_tokenizer.py --backend fast --vocab-size {vocab_size} \\
      --text-file "$1" --output "$work/tokenizer.json"
    "$python_bin" scripts/prepare_frontier_corpus.py --tokenizer-file "$work/tokenizer.json" \\
      --source "documents=1=$2" --output-dir "$3" --shard-tokens 67108864
    exit 0 ;;
  posttrain) if (( $# < 3 )); then echo "Expected CHECKPOINT_DIR DATA_DIR POST_DIR" >&2; exit 2; fi ;;
  train|generate) if (( $# < 2 )); then echo "See usage at the top of $0" >&2; exit 2; fi ;;
  *) echo "Choose inspect, demo, prepare, train, posttrain or generate" >&2; exit 2 ;;
esac
if (( {nodes} > 1 )); then
  : "${{MASTER_ADDR:?Set the host of node 0}}" "${{NODE_RANK:?Set this node index}}"
fi
launch=("$python_bin" -m torch.distributed.run --nnodes={nodes} --nproc-per-node={workers}
        --node-rank="${{NODE_RANK:-0}}" --master-addr="${{MASTER_ADDR:-127.0.0.1}}" --master-port="${{MASTER_PORT:-29500}}")
if [[ "$action" == posttrain ]]; then
  checkpoint="$1"
  data="$2"
  post_output="$3"
  shift 3
  "${{launch[@]}}" scripts/posttrain_frontier.py --device "${{FRONTIER_DEVICE:-cuda}}" \\
    --checkpoint "$checkpoint" --data "$data" --output-dir "$post_output" {post_command} "$@"
  exit 0
fi
first="$1"
second="$2"
shift 2
if [[ "$action" == train ]]; then
  "${{launch[@]}}" {command} \\
    --device "${{FRONTIER_DEVICE:-cuda}}" --model-config "$work/model.json" --corpus-manifest "$first" --output-dir "$second" "$@"
else
  "${{launch[@]}}" scripts/generate_frontier.py --device "${{FRONTIER_DEVICE:-cuda}}" \\
    --checkpoint "$first" --prompt "$second" "$@"
fi
''', []
