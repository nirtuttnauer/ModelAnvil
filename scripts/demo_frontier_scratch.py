#!/usr/bin/env python3
"""Run the exported workflow on two local CPU workers: stories, SFT, DPO and chat."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COLORS = "blue green red silver golden white violet orange".split()
ANIMALS = "fox sparrow squirrel rabbit mouse badger bear otter hedgehog wolf".split()
PROMPTS = (
    ("What did {subject} find?", "A little house.", "A wooden box.", "reading"),
    ("What was inside {subject}'s house?", "A wooden box.", "A little house.", "reading"),
    ("What is {subject}'s name?", "I don't know.", "It is Sam.", "unknown"),
)


def prepare_instructions(folder: Path) -> Path:
    """Write disjoint training, preference and held-out instruction rows."""
    folder.mkdir(parents=True, exist_ok=True)
    splits = {"sft": ANIMALS[:5], "preferences": ANIMALS[5:8], "evaluation": ANIMALS[8:]}
    for split, animals in splits.items():
        with (folder / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for color, animal in itertools.product(COLORS, animals):
                subject = f"the {color} {animal}"
                for template, chosen, rejected, category in PROMPTS:
                    row = {"prompt": template.format(subject=subject), "category": category, "source_group_id": animal}
                    if split == "sft":
                        row["response"] = chosen
                    else:
                        row.update(chosen=chosen, rejected=rejected)
                    stream.write(json.dumps(row) + "\n")
    return folder


def prepare_demo(folder: Path) -> Path:
    from modelanvil.runners.training.frontier.manifests import launch_bundle
    from modelanvil.runners.training.frontier.planner import plan_training

    model = dict(layers=2, hidden=64, heads=4, kv_heads=2, head_dim=16, intermediate=128,
                 vocab=384, context=512, experts=8, active_experts=2, expert_intermediate=32,
                 first_dense_layers=1, tied=True)
    training = {"tokens": 128_000, "sequence_length": 128, "checkpoint_every_steps": 125, "checkpoint_retention": 2,
                "post_training": {"sft_epochs": 8, "dpo_epochs": 1, "sft_learning_rate": 0.003,
                                  "dpo_learning_rate": 0.00005, "beta": 0.1, "batch_size": 8}}
    # The planner needs a cluster shape. Local execution overrides the device below.
    cluster = {"accelerator": "h200-sxm-141", "runtime": "kubernetes", "nodes": 1, "gpus_per_node": 2}
    plan = plan_training(model, training, cluster)
    script = launch_bundle(plan)["files"]["pretrain.sh"]
    places = ["by the river", "near the lake", "under the oak", "behind the hill", "beside the trail",
              "next to the gate", "near the meadow", "by the waterfall", "inside the cave"]
    times = ["at dawn", "at noon", "in the rain", "in the snow", "at dusk", "at night", "in the morning", "in the evening"]
    stories = [f"The {color} {animal} found a little house {place} {time}. Inside the house was a small wooden box."
               for color, animal, place, time in itertools.product(COLORS, ANIMALS, places, times)]
    random.Random(436).shuffle(stories)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "sample.txt").write_text("\n".join(stories[:1000]), encoding="utf-8")
    with (folder / "documents.jsonl").open("w", encoding="utf-8") as stream:
        for story in stories[1000:]:
            stream.write(json.dumps({"text": story}) + "\n")
    prepare_instructions(folder / "instructions")
    path = folder / "pretrain.sh"
    path.write_text(script)
    return path


def read_json_output(path: Path) -> dict:
    lines = path.read_text().splitlines()
    for index, line in enumerate(lines):
        if line.startswith("{"):
            return json.loads("\n".join(lines[index:]))
    raise RuntimeError(f"No JSON output found in {path}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for the tiny model, training data and metrics.")
    folder = parser.parse_args().output.resolve()
    try:
        script = prepare_demo(folder)
    except FileExistsError:
        parser.error("Use a new directory for the demo. Existing outputs are preserved.")

    def run(action, *args, label=None):
        name = label or action
        print(f"CPU demo • {name}", file=sys.stderr, flush=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        env = {**os.environ, "PYTHON": sys.executable, "FRONTIER_DEVICE": "cpu", "OMP_NUM_THREADS": "1",
               "CUDA_VISIBLE_DEVICES": "", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port, "NODE_RANK": "0"}
        with (folder / f"{name}.log").open("w") as log:
            subprocess.run(["bash", script, action, *args], cwd=ROOT, env=env, stdout=log, check=True)

    corpus, output = folder / "corpus", folder / "run"
    run("prepare", folder / "sample.txt", folder / "documents.jsonl", corpus)
    run("train", corpus / "manifest.json", output, "--learning-rate", "0.003", "--eval-every", "25", "--eval-batches", "8")
    prompt = "The blue fox"
    run("generate", output / "checkpoint", prompt, "--max-new-tokens", "32")
    result = read_json_output(folder / "generate.log")
    metrics = json.loads((output / "metrics.json").read_text())
    if result["checkpoint_digest"] != metrics["checkpoint"]["digest"]:
        raise RuntimeError("Generated text came from a different checkpoint.")
    report = {"prompt": prompt, **result, **{key: metrics[key] for key in (
        "device", "world_size", "parameter_count", "tokens_processed", "initial_validation_loss", "final_validation_loss")}}
    (folder / "generation.json").write_text(json.dumps(report, indent=2) + "\n")

    post, instructions = folder / "post", folder / "instructions"
    run("posttrain", output / "checkpoint", instructions, post, "--eval-generate-tokens", "16")
    post_report = json.loads((post / "report.json").read_text())
    (folder / "posttraining.json").write_text(json.dumps(post_report, indent=2) + "\n")
    chat_prompt = "What did the orange wolf find?"
    run("generate", post / "dpo" / "checkpoint", chat_prompt, "--max-new-tokens", "32", label="generate-chat")
    chat = {"prompt": chat_prompt, **read_json_output(folder / "generate-chat.log")}
    if chat["checkpoint_digest"] != post_report["stages"]["dpo"]["digest"]:
        raise RuntimeError("Chat reply came from a different checkpoint.")
    (folder / "chat.json").write_text(json.dumps(chat, indent=2) + "\n")
    print(json.dumps({"pretrain": report, "chat": chat,
                      "post_training": {"complete": post_report["complete"],
                                        "stages": {name: {"digest": stage["digest"], "step": stage["step"],
                                                          **{key: stage["evaluation"]["overall"][key] for key in
                                                             ("preference_accuracy", "mean_logp_margin",
                                                              "chosen_nll_per_token", "exact_match_rate")}}
                                                   for name, stage in post_report["stages"].items()}}}, indent=2))


if __name__ == "__main__":
    main()
