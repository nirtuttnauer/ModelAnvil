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
                                 "gated": True, "downloads": 5, "architecture": "qwen2"}])
        hub.return_value.list_models.assert_called_once_with(search="smol", limit=20, cardData=True, fetch_config=True)
        for query in ("", "   ", "x" * 121, None):
            with self.subTest(query=query), self.assertRaisesMessage(ValueError, "1–120 characters"):
                _search_models(query, "t", "p")

    def test_search_failures_are_reported_without_details(self, hub):
        hub.return_value.list_models.side_effect = RuntimeError("boom")
        with self.assertRaisesMessage(ValueError, "Model discovery is unavailable"):
            _search_models("smol", "t", "p")
