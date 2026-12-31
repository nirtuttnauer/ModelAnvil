"""Generative media planning: image (Nano Banana class), video (Kling class) and music (Suno class)."""
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.training.frontier.manifests import launch_bundle
from modelanvil.runners.training.frontier.media import (
    ImageSpec,
    MEDIA_PRESETS,
    MusicSpec,
    VideoSpec,
    is_media_model,
    media_breakdown,
    media_facts,
    media_rows,
    plan_media_training,
)
from modelanvil.runners.training.frontier.planner import plan_training
from modelanvil.runners.training.frontier.readiness import blocking_gaps

H100 = {"accelerator": "h100-sxm-80", "nodes": 4, "gpus_per_node": 8, "runtime": "nebius"}


class MediaMathTests(SimpleTestCase):
    def test_image_envelope_counts_backbone_frozen_encoders_and_editing_tokens(self):
        spec = MEDIA_PRESETS["image-frontier"]["spec"]
        facts = media_facts(spec)
        self.assertEqual(facts["latent_grid"], [64, 64])
        self.assertEqual(facts["image_tokens"], 4096 + 1024)
        self.assertEqual(facts["sequence_tokens"], 5632)
        counts = media_breakdown(spec)
        self.assertEqual(counts["total"], counts["backbone"] + spec.text_encoder_parameters + spec.vae_parameters)
        self.assertEqual(counts["trainable"], counts["backbone"])
        self.assertLess(counts["trainable"], counts["total"])
        self.assertGreater(counts["total"], 15_000_000_000)
        text_to_image = ImageSpec(image_conditioning_tokens=0)
        self.assertLess(media_facts(text_to_image)["sequence_tokens"], facts["sequence_tokens"])
        self.assertLess(media_facts(text_to_image)["train_flops_per_sample"], facts["train_flops_per_sample"])
        trainable_text = ImageSpec(text_encoder_trainable=True)
        self.assertEqual(media_breakdown(trainable_text)["trainable"],
                         media_breakdown(ImageSpec())["trainable"] + ImageSpec().text_encoder_parameters)
        self.assertGreater(facts["inference_flops_per_sample"], 0)
        self.assertIn("one random timestep", facts["objective"])

    def test_video_factorized_attention_is_cheaper_than_full_3d_and_audio_adds_work(self):
        base = dict(layers=8, hidden=512, heads=8, kv_heads=2, head_dim=64, intermediate=2048, text_dim=512,
                    text_tokens=64, text_encoder_parameters=10_000_000, vae_parameters=50_000_000)
        factor = VideoSpec(**base, attention_mode="factorized")
        full = VideoSpec(**base, attention_mode="full3d")
        ff, fl = media_facts(factor), media_facts(full)
        self.assertEqual(ff["frames"], 120)
        self.assertEqual(ff["latent_frames"], 30)
        self.assertEqual(ff["spatial_tokens_per_frame"], 45 * 80)
        self.assertGreater(fl["train_flops_per_sample"], ff["train_flops_per_sample"])
        self.assertEqual(ff["sequence_tokens"], fl["sequence_tokens"])
        self.assertEqual(ff["video_tokens"], 30 * 45 * 80)
        long_clip = VideoSpec(**{**base, "seconds": 10.0})
        self.assertEqual(media_facts(long_clip)["latent_frames"], 60)
        self.assertGreater(media_facts(long_clip)["train_flops_per_sample"], ff["train_flops_per_sample"])
        with_audio = VideoSpec(**base, audio_latents=128, audio_branch_parameters=1_000_000)
        self.assertEqual(media_facts(with_audio)["sequence_tokens"], ff["sequence_tokens"] + 128)
        self.assertGreater(media_breakdown(with_audio)["total"], media_breakdown(factor)["total"])
        low_res = VideoSpec(**{**base, "width": 640, "height": 360})
        self.assertLess(media_facts(low_res)["spatial_tokens_per_frame"], ff["spatial_tokens_per_frame"])

    def test_music_codec_language_model_and_latent_diffusion(self):
        ar = MEDIA_PRESETS["music-frontier"]["spec"]
        facts = media_facts(ar)
        self.assertEqual(facts["tokens_per_second"], 50 * 8)
        self.assertEqual(facts["context_tokens"], 180 * 400)
        counts = media_breakdown(ar)
        self.assertEqual(counts["total"], counts["backbone"] + ar.text_encoder_parameters + ar.codec_parameters)
        self.assertEqual(counts["trainable"], counts["backbone"])
        self.assertGreater(counts["total"], 7_000_000_000)
        self.assertGreater(facts["inference_flops_per_sample"], 0)
        diffusion = MusicSpec(generator="latent_diffusion", layers=12, hidden=1024, heads=8, kv_heads=2,
                              head_dim=64, intermediate=4096, text_dim=512, text_tokens=64,
                              text_encoder_parameters=100_000, codec_parameters=1_000_000,
                              latent_frame_rate=25, latent_dim=64, diffusion_steps=30, max_seconds=30)
        df = media_facts(diffusion)
        self.assertEqual(df["tokens_per_second"], 25)
        self.assertEqual(df["context_tokens"], 750)
        self.assertLess(df["train_flops_per_sample"], facts["train_flops_per_sample"])
        longer = MusicSpec(**{**diffusion.__dict__, "max_seconds": 60})
        self.assertGreater(media_facts(longer)["train_flops_per_sample"], df["train_flops_per_sample"])
        more_books = MusicSpec(**{**ar.__dict__, "codebooks": 4})
        self.assertLess(media_facts(more_books)["context_tokens"], facts["context_tokens"])

    def test_invalid_media_specs_raise_value_error_and_unknown_fields_are_refused(self):
        bad = [
            {"family": "hologram"}, {}, {"family": "image", "layers": 0}, {"family": "image", "heads": 8, "kv_heads": 3},
            {"family": "image", "nonsense": 1}, {"family": "image", "gated": 1},
            {"family": "video", "attention_mode": "magic"}, {"family": "video", "seconds": 0},
            {"family": "video", "audio_latents": -1},
            {"family": "music", "generator": "beats"}, {"family": "music", "codebook_size": 4},
            {"family": "music", "frame_rate": None}, {"family": "music", "codec_parameters": True},
        ]
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    plan_media_training(value, {}, H100)

    def test_media_rows_expose_three_presets_with_planning_envelopes_only(self):
        rows = media_rows()
        self.assertEqual([row["id"] for row in rows], ["image-frontier", "video-frontier", "music-frontier"])
        self.assertEqual([row["family"] for row in rows], ["image", "video", "music"])
        for row in rows:
            self.assertTrue(is_media_model(row["id"]))
            self.assertIn("Planning envelope only", row["unit_note"])
            self.assertGreater(row["sequence_tokens"], 0)
            self.assertGreater(row["flops_per_sample"], 0)


class MediaPlannerTests(SimpleTestCase):
    def test_media_presets_plan_through_the_same_planner_and_bundle_exporter(self):
        image = plan_training("image-frontier", {"samples": 200_000}, H100)
        self.assertTrue(image["feasible"])
        self.assertEqual(image["model"]["family"], "image")
        self.assertEqual(image["media"]["unit"], "images")
        self.assertEqual(image["parallel"]["layout"], "auto")
        self.assertEqual(image["compute"]["samples"], 200_000)
        self.assertEqual(image["compute"]["steps"] * image["compute"]["global_batch_samples"], image["compute"]["samples_processed"])
        self.assertIn("generative_media_training", image["execution"]["blocking_gaps"])
        self.assertIn("generative_media_training", blocking_gaps())
        self.assertEqual(image["model"]["architecture_config"]["schema_version"], "modelanvil.frontier-media-architecture.v1")
        bundle = launch_bundle(image, job_name="image-run")
        self.assertIn("k8s-jobset.yaml", bundle["files"])
        self.assertIn("TEMPLATE ONLY", bundle["files"]["k8s-jobset.yaml"])
        self.assertIn("image-frontier", bundle["files"]["README.md"])

        video = plan_training("video-frontier", {"samples": 10_000}, {"accelerator": "h200-sxm-141", "nodes": 8, "gpus_per_node": 8, "runtime": "nebius"})
        self.assertTrue(video["feasible"])
        self.assertEqual(video["media"]["unit"], "clips")
        self.assertIn("factorized", video["media"]["objective"])
        self.assertGreater(video["compute"]["wall_days"], 0)

        music = plan_training("music-frontier", {"samples": 5_000}, H100)
        self.assertTrue(music["feasible"])
        self.assertEqual(music["media"]["unit"], "songs")
        self.assertEqual(music["media"]["unit_seconds"], 180)
        self.assertIn("codec-token", music["media"]["objective"])

    def test_explicit_parallel_context_splits_long_video_sequences_and_advice_explains_failures(self):
        one = {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 1, "runtime": "kubernetes"}
        blown = plan_training("video-frontier", {"samples": 100}, one)
        self.assertFalse(blown["feasible"])
        self.assertTrue(blown["advice"])
        self.assertGreater(blown["memory"]["utilization"], 1)
        eight = {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "kubernetes"}
        unsplit = plan_training("video-frontier", {"samples": 100, "parallel": {"tensor": 1, "context": 1}}, eight)
        explicit = plan_training("video-frontier", {"samples": 100, "parallel": {"tensor": 1, "context": 4}}, eight)
        self.assertEqual(explicit["parallel"]["context"], 4)
        self.assertEqual(explicit["parallel"]["data"], 2)
        self.assertLess(explicit["memory"]["activations_bytes"], unsplit["memory"]["activations_bytes"])
        self.assertEqual(explicit["memory"]["activations_bytes"] * 4, unsplit["memory"]["activations_bytes"])
        with self.assertRaises(ValueError):
            plan_training("video-frontier", {"samples": 100, "parallel": {"context": 3}}, eight)
        with self.assertRaises(ValueError):
            plan_training("image-frontier", {"samples": 100, "parallel": {"tensor": 3}}, H100)

    def test_media_plan_validation_and_blocked_runtime(self):
        for bad in ({"tokens": 1_000_000}, {"samples": 0}, {"precision": "int4"}, {"zero_stage": 4},
                    {"activation_checkpointing": "yes"}, {"mfu": 2}, {"parallel": {"pipeline": 2}},
                    {"parallel": {"context": 3, "tensor": 1}}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_training("image-frontier", bad, H100)
        with self.assertRaises(ValueError):
            plan_training("image-frontier", {"samples": 10, "precision": "fp8"}, {"accelerator": "a100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "kubernetes"})
        blocked = plan_training("music-frontier", {"samples": 10}, {"accelerator": "h100-sxm-80", "nodes": 1, "runtime": "render"})
        self.assertFalse(blocked["feasible"])
        self.assertIsNone(blocked["memory"])
        self.assertIn("not a GPU training runtime", blocked["warnings"][0])
        # Media plans can ask for fp8 on Blackwell.
        fp8 = plan_training("image-frontier", {"samples": 1_000, "precision": "fp8"},
                            {"accelerator": "b200-sxm-180", "nodes": 1, "gpus_per_node": 8, "runtime": "nebius"})
        self.assertTrue(fp8["feasible"])
        self.assertEqual(fp8["compute"]["recompute_factor"], 1.3333)

    def test_custom_media_spec_and_sizing_does_not_misroute(self):
        plan = plan_training({"family": "image", "height": 512, "width": 512, "layers": 12, "hidden": 1024, "heads": 8,
                              "kv_heads": 2, "head_dim": 64, "intermediate": 4096, "text_dim": 512, "text_tokens": 64,
                              "text_encoder_parameters": 100_000, "vae_parameters": 1_000_000},
                             {"samples": 10_000}, H100)
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["model"]["name"], "image")
        self.assertEqual(plan["training"]["precision"], "bf16")
        self.assertFalse(is_media_model("pilot"))
        self.assertNotIn("tokens", plan["training"])


@override_settings(ALLOWED_HOSTS=["testserver"])
class MediaApiTests(TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(name="Media", slug="media")
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, name="Team", slug="team")
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name="One", slug="one")
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name="engineer", role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION="Bearer " + secret, HTTP_X_PROJECT_ID=str(self.project.pk))

    def test_catalog_lists_media_presets_and_preview_plans_them(self):
        catalog = self.client.get("/api/v1/training-runs/frontier-catalog/").json()
        self.assertEqual(catalog["media"]["families"], ["image", "video", "music"])
        self.assertEqual([row["id"] for row in catalog["media"]["presets"]], ["image-frontier", "video-frontier", "music-frontier"])
        self.assertIn("generative_media_training", catalog["readiness"]["blocking_gaps"])
        for preset_id, cluster in (
            ("image-frontier", {"accelerator": "h100-sxm-80", "nodes": 2, "gpus_per_node": 8, "runtime": "nebius"}),
            ("video-frontier", {"accelerator": "h200-sxm-141", "nodes": 4, "gpus_per_node": 8, "runtime": "nebius"}),
            ("music-frontier", {"accelerator": "h100-sxm-80", "nodes": 2, "gpus_per_node": 8, "runtime": "nebius"}),
        ):
            with self.subTest(preset=preset_id):
                response = self.client.post("/api/v1/training-runs/frontier-plan/",
                                            {"model": preset_id, "training": {"samples": 1_000}, "cluster": cluster}, format="json")
                self.assertEqual(response.status_code, 200, response.content)
                body = response.json()
                self.assertIn(body["plan"]["model"]["family"], ("image", "video", "music"))
                self.assertIn("k8s-jobset.yaml", body["bundle"]["files"])
                self.assertTrue(body["plan"]["feasible"])
        saved = self.client.post("/api/v1/training-runs/frontier-plans/",
                                 {"name": "Music plan", "model": "music-frontier", "training": {"samples": 1_000},
                                  "cluster": {"accelerator": "h100-sxm-80", "nodes": 2, "gpus_per_node": 8, "runtime": "nebius"}}, format="json")
        self.assertEqual(saved.status_code, 201, saved.content)
        self.assertEqual(saved.json()["plan"]["media"]["family"], "music")
        listed = self.client.get("/api/v1/training-runs/frontier-plans/").json()["results"]
        self.assertEqual([row["name"] for row in listed], ["Music plan"])
        # A language-model-only training key on a media plan is refused loudly.
        bad = self.client.post("/api/v1/training-runs/frontier-plan/",
                               {"model": "image-frontier", "training": {"tokens": 1_000_000}, "cluster": H100}, format="json")
        self.assertEqual(bad.status_code, 400, bad.content)
