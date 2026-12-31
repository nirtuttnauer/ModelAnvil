#!/usr/bin/env python3
"""Run the same exported training workflow on two local CPU workers and synthetic stories."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def prepare_demo(folder: Path) -> Path:
    from modelanvil.runners.training.frontier.manifests import launch_bundle
    from modelanvil.runners.training.frontier.planner import plan_training

    model = dict(layers=2, hidden=64, heads=4, kv_heads=2, head_dim=16, intermediate=128,
                 vocab=384, context=512, experts=8, active_experts=2, expert_intermediate=32,
                 first_dense_layers=1, tied=True)
    training = {"tokens": 128_000, "sequence_length": 128, "checkpoint_every_steps": 125, "checkpoint_retention": 2}
    # The planner needs a cluster shape. Local execution overrides the device below.
    cluster = {"accelerator": "h200-sxm-141", "runtime": "kubernetes", "nodes": 1, "gpus_per_node": 2}
    plan = plan_training(model, training, cluster)
    script = launch_bundle(plan)["files"]["pretrain.sh"]
    colors = "blue green red silver golden white violet orange".split()
    animals = "fox sparrow squirrel rabbit mouse badger bear otter hedgehog wolf".split()
    places = ["by the river", "near the lake", "under the oak", "behind the hill", "beside the trail",
              "next to the gate", "near the meadow", "by the waterfall", "inside the cave"]
    times = ["at dawn", "at noon", "in the rain", "in the snow", "at dusk", "at night", "in the morning", "in the evening"]
    stories = [f"The {color} {animal} found a little house {place} {time}. Inside the house was a small wooden box."
               for color, animal, place, time in itertools.product(colors, animals, places, times)]
    random.Random(436).shuffle(stories)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "sample.txt").write_text("\n".join(stories[:1000]), encoding="utf-8")
    with (folder / "documents.jsonl").open("w", encoding="utf-8") as stream:
        for story in stories[1000:]:
            stream.write(json.dumps({"text": story}) + "\n")
    path = folder / "pretrain.sh"
    path.write_text(script)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for the tiny model, training data and metrics.")
    folder = parser.parse_args().output.resolve()
    try:
        script = prepare_demo(folder)
    except FileExistsError:
        parser.error("Use a new directory for the demo. Existing outputs are preserved.")
    env = {**os.environ, "PYTHON": sys.executable, "FRONTIER_DEVICE": "cpu", "OMP_NUM_THREADS": "1",
           "CUDA_VISIBLE_DEVICES": "", "MASTER_ADDR": "127.0.0.1", "NODE_RANK": "0"}

    def run(action, *args):
        print(f"CPU demo • {action}", file=sys.stderr, flush=True)
        with (folder / f"{action}.log").open("w") as log:
            subprocess.run(["bash", script, action, *args], cwd=ROOT, env=env, stdout=log, check=True)

    corpus, output = folder / "corpus", folder / "run"
    run("prepare", folder / "sample.txt", folder / "documents.jsonl", corpus)
    run("train", corpus / "manifest.json", output, "--learning-rate", "0.003", "--eval-every", "25", "--eval-batches", "8")
    prompt = "The blue fox"
    run("generate", output / "checkpoint", prompt, "--max-new-tokens", "32")
    result = json.loads((folder / "generate.log").read_text().splitlines()[-1])
    metrics = json.loads((output / "metrics.json").read_text())
    if result["checkpoint_digest"] != metrics["checkpoint"]["digest"]:
        raise RuntimeError("Generated text came from a different checkpoint.")
    report = {"prompt": prompt, **result, **{key: metrics[key] for key in (
        "device", "world_size", "parameter_count", "tokens_processed", "initial_validation_loss", "final_validation_loss")}}
    (folder / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
