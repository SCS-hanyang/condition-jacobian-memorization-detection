"""CPU-only mathematical, pipeline, and evaluation checks; no model downloads."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from method import PromptRecord, generate_initial_noise, make_hutchinson_batch, measure_features
from evaluate import evaluate

torch.set_num_threads(2)


class LinearModel:
    def __call__(self, x, t, encoder_hidden_states):
        # alpha_bar=.75 means sigma=.5. Conversion to score gives 2*x + 3*c.
        return types.SimpleNamespace(sample=-0.5 * (2 * x + 3 * encoder_hidden_states.reshape_as(x)))


class MethodTests(unittest.TestCase):
    def setUp(self):
        self.prompts = [PromptRecord("memorized", "fixture.txt", i, i + 1, "test") for i in range(2)]
        self.x = torch.zeros(2, 1, 2, 2)
        self.c = torch.zeros(2, 2, 2)
        self.kwargs = dict(timestep=981, prediction_type="epsilon", alpha_prod_t=.75)

    def test_exact_diagonal_jacobians_and_correction(self):
        result = measure_features(LinearModel(), self.c, self.x, self.prompts, 0,
                                  distribution="rademacher", **self.kwargs)
        torch.testing.assert_close(result["jc_score"], torch.full((2,), 6.))
        # The raw input Jacobian is 2I; the feature is ||2I + I||_F = 6.
        torch.testing.assert_close(result["jx_score"], torch.full((2,), 6.))

    def test_jc_only_matches_shared_backward_and_batching(self):
        joint = measure_features(LinearModel(), self.c, self.x, self.prompts, 0,
                                 distribution="gaussian", **self.kwargs)
        jc = measure_features(LinearModel(), self.c, self.x, self.prompts, 0,
                              variant="jc", distribution="gaussian", **self.kwargs)
        self.assertNotIn("jx_score", jc)
        torch.testing.assert_close(jc["jc_score"], joint["jc_score"], rtol=0, atol=0)
        one = measure_features(LinearModel(), self.c[1:], self.x[1:], self.prompts[1:], 0,
                               distribution="gaussian", **self.kwargs)
        torch.testing.assert_close(one["jc_score"], jc["jc_score"][1:], rtol=0, atol=0)

    def test_noise_and_probes_preserve_streams(self):
        first = generate_initial_noise(torch, 4, 8, 8, 42)
        again = generate_initial_noise(torch, 4, 8, 8, 42)
        torch.testing.assert_close(first, again, rtol=0, atol=0)
        self.assertFalse(torch.equal(first, generate_initial_noise(torch, 4, 8, 8, 43)))
        for distribution in ("gaussian", "rademacher"):
            batch = make_hutchinson_batch(torch, (2, 1, 2, 2), torch.float32, "cpu",
                distribution, 123456, 2, 2, self.prompts, [0, 0], 0)
            single = make_hutchinson_batch(torch, (1, 1, 2, 2), torch.float32, "cpu",
                distribution, 123456, 2, 2, self.prompts[1:], [0], 0)
            torch.testing.assert_close(batch[1:], single, rtol=0, atol=0)


class EvaluationTests(unittest.TestCase):
    def fixture(self, directory, count=4, variant="both"):
        metadata = {"status": "completed", "num_noises": count, "variant": variant,
                    "seed": 42, "prompt_counts": {"memorized": 2, "non_memorized": 2}}
        (directory / "metadata.json").write_text(json.dumps(metadata))
        records = []
        for category in metadata["prompt_counts"]:
            for i in range(2):
                for j in range(count):
                    records.append({"category": category, "prompt_index": i, "noise_index": j,
                                    "noise_seed": 42 + j,
                                    "jc_score": 5 + i if category == "memorized" else 1 + i,
                                    **({"jx_score": i + j / 100} if variant != "jc" else {})})
        (directory / "scores.jsonl").write_text("\n".join(json.dumps(r) for r in records))
        return records

    def test_one_four_and_hundred_noise_evaluations(self):
        for count in (1, 4, 100):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                self.fixture(directory, count)
                with contextlib.redirect_stdout(io.StringIO()):
                    report = evaluate(directory)
                for row in report["summary"]:
                    self.assertEqual(row["auc_mean"], 1)
                    self.assertEqual(row["tpr_at_1pct_fpr_mean"], 1)
                    self.assertEqual(row["groups"], count // row["n"])
                    if row["groups"] == 1:
                        self.assertIsNone(row["auc_std"])

    def test_jc_only_needs_no_input_gradient(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self.fixture(directory, 1, "jc")
            with contextlib.redirect_stdout(io.StringIO()):
                report = evaluate(directory)
            self.assertEqual(report["summary"][0]["variant"], "jc")

    def test_missing_duplicate_and_nonfinite_records_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            records = self.fixture(directory)
            for invalid in (records[4:], records + records[:1],
                            [{**records[0], "jc_score": float("nan")}] + records[1:]):
                (directory / "scores.jsonl").write_text("\n".join(json.dumps(r) for r in invalid))
                with self.assertRaises(ValueError):
                    evaluate(directory)
            self.fixture(directory)
            with self.assertRaises(ValueError):
                evaluate(directory, [3])


class PipelineTests(unittest.TestCase):
    def test_local_tiny_diffusers_pipeline_both_model_families(self):
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            checkpoint = directory / "checkpoint"
            checkpoint.mkdir()
            CLIPTokenizer(vocab={"<|startoftext|>": 0, "<|endoftext|>": 1},
                merges=[], model_max_length=77).save_pretrained(checkpoint / "tokenizer")
            torch.manual_seed(123)
            CLIPTextModel(CLIPTextConfig(vocab_size=2, hidden_size=32, intermediate_size=37,
                num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=77,
                bos_token_id=0, eos_token_id=1, pad_token_id=1)).save_pretrained(checkpoint / "text_encoder")
            UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
                layers_per_block=1, block_out_channels=(16, 32),
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                cross_attention_dim=32, norm_num_groups=8, attention_head_dim=4).save_pretrained(checkpoint / "unet")
            for model, prediction in (("sd14", "epsilon"), ("sd2", "v_prediction")):
                DDPMScheduler(num_train_timesteps=1000, prediction_type=prediction).save_pretrained(checkpoint / "scheduler")
                out = directory / model
                env = {**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
                result = subprocess.run([sys.executable, str(ROOT / "run.py"), "--model", model,
                    "--model-path", str(checkpoint), "--local-files-only", "--device", "cpu",
                    "--dtype", "float32", "--num-noises", "1", "--limit-per-class", "2",
                    "--latent-resolution", "8", "--output", str(out)],
                    env=env, text=True, capture_output=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                metadata = json.loads((out / "metadata.json").read_text())
                self.assertEqual(metadata["status"], "completed")
                self.assertNotIn(str(checkpoint), (out / "metadata.json").read_text())
                self.assertEqual(metadata["prediction_type"], prediction)
                self.assertEqual(metadata["probe_distribution"], "rademacher")
                self.assertEqual(metadata["target"], "score")
                self.assertTrue(metadata["identity_correction"])
                self.assertEqual(len(json.loads((out / "metrics.json").read_text())["summary"]), 2)


if __name__ == "__main__":
    unittest.main()
