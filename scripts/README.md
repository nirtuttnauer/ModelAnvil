# Scripts Index

Operational, qualification, inference, scoring, and release scripts live here.
All entry points remain at the top level of `scripts/` to keep CI workflows,
`Makefile` targets, and test harnesses stable.

## Categories

- **Qualification (`qualify_*.py`)**: End-to-end hardware, dataset-bank, RLHF, GRPO, quantization, and self-host qualification harnesses.
- **Candidate Inference (`*_infer.py`, `inference_protocol_client.py`, `inference_bench/`)**: Standalone inference drivers for CPU, HF, MLX, VLM, audio, tool, and native-adapter candidates, plus the inference benchmark suite.
- **Scoring & Verification (`score_*.py`, `verify_*.py`, `alignment_verifier.py`, `replay_evaluation_gate.py`)**: Candidate scoring, export verification, and evaluation gate replay tools.
- **Self-Host, Release & Ops (`build_selfhost_release.py`, `install_selfhost.py`, `drill_selfhost.py`, `beta_release_manifest.py`, `version.py`, `local_restore_drill.py`, `rehearse_restore_copy.py`, `premerge.py`)**: Release packaging, version checks, restore drills, and pre-merge verification.
- **Smoke, E2E & Benchmarks (`golden_path.py`, `golden_path.sh`, `smoke.py`, `production_smoke.py`, `production_integration.py`, `e2e_server.py`, `benchmark_mlx_training.py`, `measure_*.py`)**: Smoke tests, golden-path checks, and performance measurements.
- **Docs, RAG & Fixtures (`api_routes.py`, `build_documentation_corpus.py`, `rag_report.py`, `capture_story_fixtures.py`, `license_table.py`, `capability_labels.py`)**: Documentation generation, RAG evaluation reports, and UI story fixture capture.
