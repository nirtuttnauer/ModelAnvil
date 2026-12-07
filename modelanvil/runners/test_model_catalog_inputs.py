"""Input validation for Hub model discovery and snapshot inspection, without network access."""
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase

from modelanvil.core.privacy import PrivacyRefused
from modelanvil.runners import model_catalog
from modelanvil.runners.model_catalog import _inspect_model, _search_models, filename_allowed, repo_id, revision_id
from modelanvil.runners.training import hf_runtime

REV = "a" * 40


def sibling(name, size=100, sha=None):
    return SimpleNamespace(rfilename=name, size=size, lfs=SimpleNamespace(sha256=sha) if sha else None)


def info(siblings, *, sha=REV, license="apache-2.0", config=None, total=None, gated=False):
    return SimpleNamespace(sha=sha, siblings=siblings, card_data={"license": license} if license else {},
                           config={"model_type": "llama"} if config is None else config,
                           safetensors=SimpleNamespace(total=total) if total is not None else None,
                           gated=gated, pipeline_tag="text-generation")


class IdentifierValidationTests(SimpleTestCase):
    def test_repo_ids_must_be_owner_slash_model(self):
        for value in ("HuggingFaceTB/SmolLM2-135M", "a/b", "org_1/model.v2-final"):
            self.assertEqual(repo_id(value), value)
        for value in (None, 42, "", "model", "a/b/c", "/model", "owner/", "-owner/model", "owner/.model",
                      "owner/mo..del", "own er/model", "owner/model?x=1", "o" * 97 + "/m"):
            with self.subTest(value=value), self.assertRaisesMessage(ValueError, "owner/model form"):
                repo_id(value)

    def test_revisions_must_be_full_lowercase_commit_hashes(self):
        self.assertEqual(revision_id(REV), REV)
        for value in (None, "main", "a" * 39, "a" * 41, "A" * 40, "g" * 40):
            with self.subTest(value=value), self.assertRaisesMessage(ValueError, "40-character commit"):
                revision_id(value)


class FilenameAllowListTests(SimpleTestCase):
    def test_known_config_tokenizer_and_safe_weight_names_are_allowed(self):
        for name in ("config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors",
                     "model-00001-of-00002.safetensors", "adapter_model.safetensors", "adapters.safetensors",
                     "SmolLM2-135M.Q4_K_M.gguf", "encoder/config.json", "tokenizer/tokenizer.json"):
            with self.subTest(name=name):
                self.assertTrue(filename_allowed(name))

    def test_traversal_nested_pickle_and_remote_code_files_are_refused(self):
        for name in ("../config.json", "sub/config.json", "a\\config.json", "pytorch_model.bin", "model.ckpt",
                     "modeling_custom.py", "model-1-of-2.safetensors", "weights.safetensors", "..gguf", "x/../y.gguf",
                     ".gguf", "README.md", None, 7):
            with self.subTest(name=name):
                self.assertFalse(filename_allowed(name))


@patch.object(model_catalog, "hub_client")
class InspectModelTests(SimpleTestCase):
    def inspect(self, hub, model_info, **kwargs):
        hub.return_value.model_info.return_value = model_info
        return _inspect_model("owner/model", REV, "tenant", "project", **kwargs)

    def test_safetensors_plan_keeps_allowed_files_and_reports_runtime_actions(self, hub):
        plan = self.inspect(hub, info([
            sibling("config.json", 500), sibling("model.safetensors", 2000, sha="f" * 64),
            sibling("pytorch_model.bin", 9999), sibling("modeling_x.py", 10), sibling("model.Q4.gguf", 50),
        ], total=135_000_000))
        self.assertEqual(set(plan["files"]), {"config.json", "model.safetensors"})
        self.assertEqual(plan["files"]["model.safetensors"], {"byte_size": 2000, "sha256": "f" * 64})
        self.assertIsNone(plan["files"]["config.json"]["sha256"])
        self.assertEqual(plan["byte_size"], 2500)
        self.assertEqual(plan["memory_requirements"]["weights_bytes"], 2000)
        self.assertEqual(plan["runtime_actions"], {"chat": "load_validation_required",
                                                   "training": "unsupported_in_current_recipe"})
        self.assertFalse(plan["training_supported"])
        self.assertIsNone(plan["memory_requirements"]["training"])
        hub.return_value.model_info.assert_called_once_with("owner/model", revision=REV, files_metadata=True, timeout=15)

    def test_chat_is_unsupported_for_large_quantized_or_unknown_architectures(self, hub):
        files = [sibling("config.json"), sibling("model.safetensors")]
        for config, total in (({"model_type": "llama"}, 400_000_000),
                              ({"model_type": "llama", "quantization_config": {"bits": 4}}, None),
                              ({"model_type": "bert"}, None)):
            with self.subTest(config=config, total=total):
                plan = self.inspect(hub, info(files, config=config, total=total))
                self.assertEqual(plan["runtime_actions"]["chat"], "unsupported_in_current_runtime")

    def test_gguf_plan_imports_only_the_selected_file(self, hub):
        plan = self.inspect(hub, info([sibling("a.Q4.gguf", 10), sibling("b.Q8.gguf", 20), sibling("config.json")]),
                            format="gguf", filename="b.Q8.gguf")
        self.assertEqual(set(plan["files"]), {"b.Q8.gguf"}, "GGUF imports carry no auxiliary files")
        self.assertEqual(plan["runtime_actions"]["chat"], "requires_cpu_llama_cpp")

    def test_pinned_training_source_is_marked_trainable(self, hub):
        hub.return_value.model_info.return_value = info([sibling("config.json"), sibling("model.safetensors")],
                                                        sha=hf_runtime.SOURCE["revision"])
        plan = _inspect_model(hf_runtime.SOURCE["repo_id"], hf_runtime.SOURCE["revision"], "t", "p")
        self.assertTrue(plan["training_supported"])
        self.assertEqual(plan["runtime_actions"]["training"], "pinned_recipe_supported")
        self.assertIsNotNone(plan["memory_requirements"]["training"])

    def test_snapshot_rules_refuse_unsafe_or_unbounded_imports(self, hub):
        cases = [
            ("Select Safetensors, GGUF or MLX.", info([sibling("config.json")]), {"format": "pickle"}),
            ("different model revision", info([sibling("config.json"), sibling("model.safetensors")], sha="b" * 40), {}),
            ("needs a configuration and safe model weights", info([sibling("model.safetensors")]), {}),
            ("needs a configuration and safe model weights", info([sibling("config.json"), sibling("pytorch_model.bin")]), {}),
            ("declared positive byte sizes", info([sibling("config.json", 0), sibling("model.safetensors")]), {}),
            ("declared positive byte sizes", info([sibling("config.json", None), sibling("model.safetensors")]), {}),
            ("at most 64 files and 8 GiB", info([sibling("config.json"), sibling("model.safetensors", 9 * 1024**3)]), {}),
            ("at most 64 files and 8 GiB", info([sibling("config.json")]), {"format": "gguf", "filename": "x.gguf"}),
            ("Auxiliary model files must fit within 8 MiB.",
             info([sibling("config.json", 9 * 1024**2), sibling("model.safetensors")]), {}),
            ("license evidence", info([sibling("config.json"), sibling("model.safetensors")], license=None), {}),
        ]
        for message, model_info, kwargs in cases:
            with self.subTest(message=message, kwargs=kwargs), self.assertRaisesMessage(ValueError, message):
                self.inspect(hub, model_info, **kwargs)

    def test_hub_errors_are_generic_but_privacy_refusals_pass_through(self, hub):
        hub.return_value.model_info.side_effect = ConnectionError("secret-token in url")
        with self.assertRaises(ValueError) as caught:
            _inspect_model("owner/model", REV, "t", "p")
        self.assertNotIn("secret-token", str(caught.exception))
        hub.return_value.model_info.side_effect = PrivacyRefused("offline")
        with self.assertRaises(PrivacyRefused):
            _inspect_model("owner/model", REV, "t", "p")

    def test_identifiers_are_validated_before_any_hub_call(self, hub):
        with self.assertRaises(ValueError):
            _inspect_model("../etc", REV, "t", "p")
        with self.assertRaises(ValueError):
            _inspect_model("owner/model", "main", "t", "p")
        hub.assert_not_called()


@patch.object(model_catalog, "hub_client")
class SearchModelsTests(SimpleTestCase):
    def test_search_maps_hub_rows_and_bounds_the_query(self, hub):
        hub.return_value.list_models.return_value = [SimpleNamespace(
            id="owner/model", sha=REV, pipeline_tag="text-generation", card_data=None, gated="manual",
            downloads=5, config={"model_type": "qwen2"})]
        rows = _search_models("  smol  ", "t", "p")
        self.assertEqual(rows, [{"repo_id": "owner/model", "revision": REV, "task": "text-generation", "license": None,
                                 "gated": True, "private": False, "downloads": 5, "likes": None, "architecture": "qwen2", "parameters": None,
                                 "context_length": None, "formats": [], "quantizations": [], "gguf_files": 0, "gguf_variants": [],
                                 "base_model": None, "last_modified": None}])
        hub.return_value.list_models.assert_called_once_with(search="smol", limit=30, expand=model_catalog.HUB_EXPAND, sort="downloads")
        for query in ("", "   ", "x" * 121, None):
            with self.subTest(query=query), self.assertRaisesMessage(ValueError, "1–120 characters"):
                _search_models(query, "t", "p")

    def test_filters_become_hub_parameters_and_browse_without_a_query(self, hub):
        hub.return_value.list_models.return_value = []
        _search_models("", "t", "p", {"task": "text-generation", "license": "apache-2.0", "format": "gguf", "size": "small", "sort": "likes"})
        hub.return_value.list_models.assert_called_once_with(limit=30, expand=model_catalog.HUB_EXPAND, sort="likes",
            filter=["license:apache-2.0", "gguf"], pipeline_tag="text-generation", num_parameters="min:1B,max:4B")
        hub.reset_mock()
        _search_models(None, "t", "p", {"sort": "trending"})
        self.assertEqual(hub.return_value.list_models.call_args.kwargs["sort"], "trending_score")

    def test_unknown_filter_values_are_refused_before_any_hub_call(self, hub):
        for key in ("task", "license", "format", "size", "sort"):
            with self.subTest(key=key), self.assertRaisesMessage(ValueError, f"supported {key} filter"):
                _search_models("smol", "t", "p", {key: "../../x"})
        hub.assert_not_called()

    def test_rows_report_formats_quantizations_parameters_and_context(self, hub):
        siblings = [SimpleNamespace(rfilename=n) for n in (
            "Qwen3-8B-Q4_K_M.gguf", "Qwen3-8B-Q8_0.gguf", "Qwen3-8B-UD-IQ2_XXS.gguf", "Qwen3-8B-BF16.gguf", "README.md", "nested/evil.gguf",
            "mmproj-Qwen3-8B-F16.gguf", "Qwen3-8B-Q6_K-00001-of-00002.gguf")]
        hub.return_value.list_models.return_value = [SimpleNamespace(
            id="unsloth/Qwen3-8B-GGUF", sha=REV, pipeline_tag="text-generation", card_data={"license": "apache-2.0", "base_model": "Qwen/Qwen3-8B"},
            gated=False, downloads=10, likes=3, config={}, tags=["gguf", "license:apache-2.0"], siblings=siblings,
            gguf={"total": 8190735360, "architecture": "qwen3", "context_length": 40960}, safetensors=None, library_name=None,
            last_modified=None)]
        row = _search_models("qwen3", "t", "p")[0]
        self.assertEqual(row["formats"], ["gguf"])
        self.assertEqual(row["quantizations"], ["BF16", "F16", "IQ2_XXS", "Q4_K_M", "Q6_K", "Q8_0"])
        self.assertEqual(row["gguf_variants"][1:3], [{"quantization": "IQ2_XXS", "filename": "Qwen3-8B-UD-IQ2_XXS.gguf"},
                                                    {"quantization": "Q4_K_M", "filename": "Qwen3-8B-Q4_K_M.gguf"}])
        self.assertNotIn("Q6_K", [v["quantization"] for v in row["gguf_variants"]])
        self.assertNotIn("F16", [v["quantization"] for v in row["gguf_variants"]])
        self.assertEqual((row["gguf_files"], row["parameters"], row["context_length"], row["architecture"]), (6, 8190735360, 40960, "qwen3"))
        self.assertEqual((row["license"], row["base_model"], row["likes"]), ("apache-2.0", "Qwen/Qwen3-8B", 3))

    def test_quantization_names_are_read_from_gguf_filenames(self, hub):
        cases = {"gemma-4-E4B-it-UD-Q4_K_XL.gguf": "Q4_K_XL", "model-q8_0.gguf": "Q8_0", "x-IQ4_XS.gguf": "IQ4_XS",
                 "x-F16.gguf": "F16", "x-Q5_K_S-00001-of-00002.gguf": "Q5_K_S", "plain.gguf": None, "E4B.gguf": None}
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(model_catalog.quantization_of(name), expected)
        hub.assert_not_called()

    def test_staff_picks_are_local_and_well_formed(self, hub):
        picks = model_catalog.staff_picks()
        collections = {c["id"] for c in picks["collections"]}
        self.assertGreaterEqual(len(picks["picks"]), 8)
        for pick in picks["picks"]:
            with self.subTest(pick=pick["repo_id"]):
                repo_id(pick["repo_id"])
                self.assertIn(pick["collection"], collections)
                self.assertIn(pick["recommended_format"], model_catalog.HUB_FORMATS)
                self.assertTrue(pick["summary"] and pick["license"] and pick["parameters"] > 0)
                if pick["recommended_format"] == "gguf":
                    repo_id(pick["gguf_repo"])
        hub.assert_not_called()

    def test_search_failures_are_reported_without_details(self, hub):
        hub.return_value.list_models.side_effect = RuntimeError("boom")
        with self.assertRaisesMessage(ValueError, "Model discovery is unavailable"):
            _search_models("smol", "t", "p")


@patch.object(model_catalog, "hub_client")
class ModelCardTests(SimpleTestCase):
    def card_info(self):
        from huggingface_hub.repocard_data import EvalResult
        return SimpleNamespace(
            id="unsloth/Qwen3-8B-GGUF", sha=REV, pipeline_tag="text-generation", gated=False, downloads=9, likes=2,
            card_data={"license": "apache-2.0", "language": ["en", "zh"], "datasets": "open/data", "base_model": "Qwen/Qwen3-8B"},
            config={}, tags=["gguf", "license:apache-2.0", "conversational"], library_name=None, last_modified=None,
            gguf={"total": 8190735360, "context_length": 40960}, safetensors=None,
            siblings=[sibling("Qwen3-8B-Q4_K_M.gguf", 5027783488), sibling("Qwen3-8B-Q8_0.gguf", 8709519424),
                      sibling("README.md", 900), sibling("config.json", 700)],
            eval_results=[EvalResult(task_type="text-generation", dataset_type="mmlu", dataset_name="MMLU", metric_type="acc", metric_value=71.2, verified=True),
                          EvalResult(task_type="text-generation", dataset_type="x", dataset_name="X", metric_type="acc", metric_value="n/a")])

    def test_card_lists_files_variants_benchmarks_and_readme(self, hub):
        hub.return_value.model_info.return_value = self.card_info()
        with patch.object(model_catalog, "_readme", return_value=("# Qwen3", False)) as readme:
            card = model_catalog._model_card("unsloth/Qwen3-8B-GGUF", "t", "p")
        hub.return_value.model_info.assert_called_once_with("unsloth/Qwen3-8B-GGUF", files_metadata=True, timeout=15)
        readme.assert_called_once_with("unsloth/Qwen3-8B-GGUF", REV, "t", "p")
        self.assertEqual(card["gguf_variants"], [{"quantization": "Q4_K_M", "filename": "Qwen3-8B-Q4_K_M.gguf", "byte_size": 5027783488},
                                                 {"quantization": "Q8_0", "filename": "Qwen3-8B-Q8_0.gguf", "byte_size": 8709519424}])
        self.assertEqual(card["benchmarks"], [{"task": "text-generation", "dataset": "MMLU", "metric": "acc", "value": 71.2, "verified": True}])
        self.assertEqual((card["languages"], card["datasets"], card["tags"]), (["en", "zh"], ["open/data"], ["gguf", "conversational"]))
        self.assertEqual([f["kind"] for f in card["files"]], ["gguf", "gguf", "other", "config"])
        self.assertEqual((card["readme"], card["import_limit_bytes"], card["training_supported"]), ("# Qwen3", model_catalog.MAX_BYTES, False))

    def test_card_refuses_bad_ids_and_hides_hub_errors(self, hub):
        with self.assertRaises(ValueError):
            model_catalog._model_card("../x", "t", "p")
        hub.assert_not_called()
        hub.return_value.model_info.side_effect = RuntimeError("secret detail")
        with self.assertRaisesMessage(ValueError, "Model details are unavailable"):
            model_catalog._model_card("owner/model", "t", "p")

    def test_readme_strips_front_matter_and_caps_size(self, hub):
        class Response:
            status_code = 200
            def __init__(self, body): self.body = body
            def iter_content(self, chunk_size): yield from (self.body[i:i + chunk_size] for i in range(0, len(self.body), chunk_size))
            def __enter__(self): return self
            def __exit__(self, *a): return False
        class Session:
            def __init__(self, body): self.body = body
            def get(self, *a, **k): return Response(self.body)
            def __enter__(self): return self
            def __exit__(self, *a): return False
        with patch("modelanvil.core.privacy.guarded_session", return_value=Session(b"---\nlicense: mit\n---\n\n# Title\nBody")):
            self.assertEqual(model_catalog._readme("owner/model", REV, "t", "p"), ("# Title\nBody", False))
        with patch("modelanvil.core.privacy.guarded_session", return_value=Session(b"x" * (model_catalog.README_MAX_BYTES + 10))):
            text, truncated = model_catalog._readme("owner/model", REV, "t", "p")
        self.assertEqual((len(text), truncated), (model_catalog.README_MAX_BYTES, True))
        hub.assert_not_called()
