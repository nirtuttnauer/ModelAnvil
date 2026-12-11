// A passport recorded from a real local install (seeded ticket-triage run); see docs/engineering/model-passport.md.
export const recordedPassport = {
 "schema": "modelanvil.passport/v1",
 "issued_at": "2026-12-11T00:25:37.968548+00:00",
 "issuer": {
  "product": "ModelAnvil",
  "version": "0.2.1",
  "algorithm": "ed25519",
  "key_id": "ed25519:f99401f5db88ad5b",
  "public_key": "5Mhm-zQf2Tf-MwkV_FZlh93zvQ1awfLaG8iIrkcDPbI"
 },
 "model": {
  "id": "01a2627a-63cf-71b4-aa64-93bb417fa00b",
  "name": "ticket-triage",
  "version": 2,
  "architecture": "llama",
  "parameters": 134515008,
  "license": "apache-2.0",
  "source_repo": null,
  "description": "Sorts incoming support tickets into billing, shipping, account and bug.",
  "intended_tasks": [
   "classification"
  ],
  "state": "draft"
 },
 "base_model": {
  "id": "01a2627a-63bc-70cb-aa21-fadf1e8ea9d1",
  "name": "ticket-triage",
  "version": 1,
  "architecture": "llama",
  "parameters": 134515008,
  "license": "apache-2.0",
  "source_repo": null
 },
 "lineage": [
  {
   "model": "ticket-triage r2",
   "model_id": "01a2627a-63cf-71b4-aa64-93bb417fa00b",
   "trained_by_run": "01a2627a-63d1-70f3-a12a-39253d8f5240",
   "method": "lora_adapter",
   "dataset": "ticket-triage r3",
   "completed_at": "2026-12-10T23:46:57.820344+00:00"
  },
  {
   "model": "ticket-triage r1",
   "model_id": "01a2627a-63bc-70cb-aa21-fadf1e8ea9d1",
   "trained_by_run": "01a2627a-63bf-7c13-9aa3-82205eb75b47",
   "method": "lora_adapter",
   "dataset": "ticket-triage r3",
   "completed_at": "2026-12-09T22:21:57.820344+00:00"
  },
  {
   "model": "SmolLM2-135M-Instruct r1",
   "model_id": "01a2627a-63a6-74aa-81c4-b8bd1d9cd6ba",
   "trained_by_run": null,
   "method": "imported",
   "dataset": null,
   "completed_at": null,
   "source_repo": "HuggingFaceTB/SmolLM2-135M-Instruct"
  }
 ],
 "data": {
  "dataset": "ticket-triage",
  "revision": 3,
  "rows": 2252,
  "manifest_digest": "4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f",
  "examples": {
   "train": 1800,
   "validation": 226,
   "test": 226
  },
  "sources": [
   {
    "kind": "upload",
    "name": "Support inbox export",
    "revision": "2026-11",
    "items": 1840,
    "license": "Proprietary (own data)",
    "digest": null
   },
   {
    "kind": "crawler",
    "name": "Public FAQ pages",
    "revision": "2026-12-01",
    "items": 412,
    "license": "CC-BY-4.0",
    "digest": null
   }
  ],
  "licenses": [
   "CC-BY-4.0",
   "Proprietary (own data)"
  ],
  "licenses_declared": true
 },
 "training": {
  "run_id": "01a2627a-63d1-70f3-a12a-39253d8f5240",
  "method": "lora_adapter",
  "runtime": "hf-general-sft",
  "device": {
   "backend": "mps",
   "name": "Apple M3 Max"
  },
  "steps": 160,
  "epochs": 2,
  "learning_rate": 0.0002,
  "adapter_rank": 16,
  "trainable_parameters": null,
  "seed": 42,
  "early_stopping": false,
  "distillation": false,
  "verdict": "still_improving",
  "best_step": 160,
  "best_validation_loss": 0.798,
  "final_training_loss": 0.665,
  "duration_seconds": 840.0,
  "cost": null,
  "runtime_contract": "c0ffee12",
  "started_at": "2026-12-10T23:32:57.820344+00:00",
  "completed_at": "2026-12-10T23:46:57.820344+00:00"
 },
 "evaluations": [
  {
   "run_id": "01a2627a-63e4-732c-9583-7ec0ba28a321",
   "suite": "Ticket labels (held out)",
   "suite_version": 2,
   "scorer": "label",
   "baseline": "SmolLM2-135M-Instruct r1",
   "completed_at": "2026-12-11T00:01:57.820344+00:00",
   "metrics": [
    {
     "key": "accuracy",
     "slice": "all",
     "value": 0.915,
     "cases": 200,
     "interval": {
      "low": 0.87,
      "high": 0.95
     }
    }
   ],
   "baseline_metrics": [
    {
     "key": "accuracy",
     "slice": "all",
     "value": 0.615
    }
   ],
   "comparable_with_baseline": false,
   "coverage": {
    "completed": 200,
    "missing": 0,
    "failed": 17,
    "total": 200
   }
  }
 ],
 "device_benchmarks": [
  {
   "kind": "training",
   "device": "Apple M3 Max",
   "backend": "mps",
   "runtime": "hf-general-sft",
   "unit": "examples_per_second",
   "value": 41.5,
   "samples": 160
  },
  {
   "kind": "inference",
   "device": "this ModelAnvil server",
   "backend": null,
   "runtime": "local",
   "unit": "tokens_per_second",
   "value": 54.55,
   "latency_p50_s": 0.41,
   "latency_p95_s": 0.52,
   "samples": 6
  }
 ],
 "known_failures": [
  {
   "case_id": "c0",
   "slice": "all",
   "score": 0.0,
   "reason": "Said shipping, expected billing"
  },
  {
   "case_id": "c1",
   "slice": "all",
   "score": 0.0,
   "reason": "Said account, expected bug"
  },
  {
   "case_id": "c10",
   "slice": "all",
   "score": 0.0,
   "reason": "Said account, expected bug"
  },
  {
   "case_id": "c11",
   "slice": "all",
   "score": 0.0,
   "reason": "Said billing, expected account"
  },
  {
   "case_id": "c12",
   "slice": "all",
   "score": 0.0,
   "reason": "Said shipping, expected billing"
  }
 ],
 "includes_examples": false,
 "digest": "sha256:1e39ea2e3779781ef683798fc222de94d68e3dead4a5239d5aea7a0de43baece",
 "signature": {
  "algorithm": "ed25519",
  "key_id": "ed25519:f99401f5db88ad5b",
  "public_key": "5Mhm-zQf2Tf-MwkV_FZlh93zvQ1awfLaG8iIrkcDPbI",
  "value": "VI5LXQtt0n7ty0JI_jeJEdq_oxnoQNgzEjPTJu3ZxEpK2VSMSgyZg3bYRDz35Llql8JhYSo789HrSd_u781CAg"
 }
} as const;
