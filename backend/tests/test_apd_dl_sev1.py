"""Comprehensive pure-logic unit & end-to-end tests for APD-DL v2.2 SE-V1 upgrade (NO GPU, NO PyTorch training)."""

from __future__ import annotations

import ast
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from training import __version__
from training.config import DEFAULTS, load_config
from training.dataset import IN_CHANNELS, PatchStore, make_split, sanitize_image
from training.label_refiner import PGPLRRefiner, diff_stats
from training.losses import compute_class_weights, untilt_logits, untilt_probs
from training.metrics import evaluate_probs_vs_gt, evaluate_probs_vs_pseudo, evaluate_pseudo_vs_gt, li_threshold
from training.models import BaseModel
from training.trainer import IterativeEngine, TemporalAccumulator, TrainingCancelledError, run_apd_dl_pipeline
from training.trimask import generate_trimask_rvw


class MockSEV1LinearModel(BaseModel):
    """Lightweight pure-NumPy 64-channel SE-V1 model implementing BaseModel (zero PyTorch/GPU execution)."""

    def __init__(
        self,
        in_channels: int = 64,
        base_channels: int = 64,
        out_channels: int = 1,
        device: str = "cpu",
    ) -> None:
        self.params = {
            "in_channels": int(in_channels),
            "base_channels": int(base_channels),
            "out_channels": int(out_channels),
        }
        self.bias = 0.0
        self.scale = 1.0
        self.meta: Dict[str, Any] = {}

    def fit(
        self,
        store: Any,
        train_keys: Sequence[str],
        labels: Dict[str, np.ndarray],
        class_weights: Tuple[float, float],
        epochs: int,
        batch_size: int,
        lr: float,
        lr_schedule: str = "cosine",
        min_lr: float = 1e-6,
        round_idx: int = 1,
        shuffle_seed: int = 1234,
        fixed_epoch_shuffle: bool = False,
        drop_last: bool = False,
        amp: bool = False,
        channels_last: bool = False,
        on_epoch_end: Optional[Callable[..., bool]] = None,
        resume_ckpt: Optional[Dict[str, Any]] = None,
    ) -> None:
        # Verify every sample in SE-V1 store has 64 sanitized finite channels
        for k in train_keys:
            sample = store.get(k)
            assert sample.img.shape[0] == self.params["in_channels"], (
                f"Expected {self.params['in_channels']} SE-V1 bands, got {sample.img.shape[0]}"
            )
            assert np.isfinite(sample.img).all(), "Sample image contains non-finite values"

        w_r, w_n = class_weights
        self.bias = math.log(max(w_r, 1e-12) / max(w_n, 1e-12))
        self.scale = 5.0
        for ep in range(1, epochs + 1):
            if on_epoch_end is not None:
                stop = on_epoch_end(
                    epoch=ep,
                    train_loss=0.25 / ep,
                    train_acc=0.92,
                    optimizer=None,
                    scaler=None,
                    scheduler=None,
                )
                if stop:
                    break

    def _forward_logits(self, img: np.ndarray) -> np.ndarray:
        # Use mean of first 4 SE-V1 embedding channels (A00..A03) as synthetic signal
        sig = img[:4].mean(axis=0)
        return (self.scale * (sig - 0.5) + self.bias).astype(np.float32)

    def predict_logits_and_proba(self, store: Any, keys: Sequence[str], batch_size: int = 16):
        logits_out: Dict[str, np.ndarray] = {}
        probs_out: Dict[str, np.ndarray] = {}
        for k in keys:
            z = self._forward_logits(store.get(k).img)
            p = (1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))).astype(np.float32)
            logits_out[k] = z
            probs_out[k] = p
        return logits_out, probs_out

    def predict_with_loss(
        self,
        store: Any,
        keys: Sequence[str],
        labels: Dict[str, np.ndarray],
        class_weights: Tuple[float, float],
        batch_size: int = 16,
    ):
        logits_out, probs_out = self.predict_logits_and_proba(store, keys, batch_size=batch_size)
        return logits_out, probs_out, 0.18

    def save(self, path: str | Path) -> None:
        self.save_with_metadata(path)

    def save_with_metadata(self, path: str | Path, extra: Optional[Dict[str, Any]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta_json = str(extra or {})
        with open(path, "wb") as f:
            np.savez(f, bias=np.array(self.bias), scale=np.array(self.scale), meta=np.array(meta_json))

    def load(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as d:
            self.bias = float(d["bias"])
            self.scale = float(d["scale"])


class TestAPDDLv22SEV1(unittest.TestCase):
    def test_version_and_sev1_defaults(self):
        self.assertEqual(__version__, "2.2.0")
        self.assertEqual(IN_CHANNELS, 64)
        self.assertEqual(DEFAULTS["data"]["modality"], "sev1")
        self.assertEqual(DEFAULTS["model"]["params"]["in_channels"], 64)
        self.assertEqual(DEFAULTS["model"]["params"]["out_channels"], 1)

        cfg1 = load_config(BACKEND_ROOT / "configs" / "sev1_nogt_pgplr_candtopk_qspace_s42.json")
        self.assertEqual(cfg1["data"]["modality"], "sev1")
        self.assertEqual(cfg1["model"]["params"]["in_channels"], 64)
        self.assertEqual(cfg1["refiner"]["pool_mode"], "candidate_topk")
        self.assertEqual(cfg1["eval"]["prob_space"], "q")

        cfg2 = load_config(BACKEND_ROOT / "configs" / "sev1_legacy_k01_compat_s42.json")
        self.assertEqual(cfg2["data"]["modality"], "sev1")
        self.assertEqual(cfg2["model"]["params"]["in_channels"], 64)
        self.assertEqual(cfg2["refiner"]["pool_mode"], "global_lock")
        self.assertEqual(cfg2["eval"]["final_threshold"], "li")

    def test_sanitize_64band_sev1_image(self):
        img = np.ones((64, 8, 8), dtype=np.float32) * 0.25
        img[0, 0, 0] = np.nan
        img[12, 3, 4] = np.inf
        img[63, :, :] = np.nan  # all-NaN band -> 0.0
        clean = sanitize_image(img)
        self.assertEqual(clean.shape, (64, 8, 8))
        self.assertTrue(np.isfinite(clean).all())
        self.assertAlmostEqual(float(clean[0, 0, 0]), 0.25, places=6)
        self.assertAlmostEqual(float(clean[12, 3, 4]), 0.25, places=6)
        self.assertTrue(np.all(clean[63] == 0.0))

    def test_untilt_logit_vs_prob_equivalence(self):
        rng = np.random.RandomState(0)
        z = rng.uniform(-5.0, 5.0, size=(32, 32)).astype(np.float32)
        p = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        w_r, w_n = 0.754, 0.246

        q_from_z = untilt_logits(z, w_r, w_n)
        q_from_p = untilt_probs(p, w_r, w_n)
        np.testing.assert_allclose(q_from_z, q_from_p, atol=1e-6)
        self.assertAlmostEqual(float(untilt_probs(np.array([w_r], dtype=np.float32), w_r, w_n)[0]), 0.5, places=6)

    def test_class_weights_modes(self):
        labels = {"CA/p1": np.array([[1, 1, 2, 2], [0, 0, 0, 0]], dtype=np.uint8)}
        w_r, w_n = compute_class_weights(labels, ["CA/p1"], mode="paper")
        expected_wr = math.sqrt(4.0) / (math.sqrt(4.0) + math.sqrt(2.0))
        self.assertAlmostEqual(w_r, expected_wr, places=6)
        self.assertAlmostEqual(w_r + w_n, 1.0, places=6)
        self.assertEqual(compute_class_weights(labels, ["CA/p1"], mode="unweighted"), (0.5, 0.5))
        self.assertEqual(compute_class_weights(labels, ["CA/p1"], mode="legacy"), (1.0, 0.3))

    def test_trimask_rvw_v22_rules_and_nan_safety(self):
        red = np.array([[0.10, 0.10, 0.05, np.nan]], dtype=np.float32)
        green = np.array([[0.11, 0.02, 0.05, 0.10]], dtype=np.float32)
        nir = np.array([[0.18, 0.18, 0.05, 0.18]], dtype=np.float32)
        swir = np.array([[0.09, 0.09, 0.50, 0.09]], dtype=np.float32)

        lbl, diag = generate_trimask_rvw(red, green, nir, swir, return_diagnostics=True)
        self.assertTrue(bool(diag["region_a"][0, 0]))
        self.assertEqual(int(lbl[0, 0]), 1)
        self.assertEqual(int(lbl[0, 1]), 2)
        self.assertEqual(int(lbl[0, 2]), 0)
        self.assertEqual(int(lbl[0, 3]), 0)

    def test_pgplr_candidate_topk_and_global_lock_and_stability(self):
        rng = np.random.RandomState(7)
        n = 1000
        lbl_tr = np.zeros(n, dtype=np.uint8)
        lbl_tr[:120] = 1
        lbl_tr[120:200] = 2

        q_tr = np.zeros(n, dtype=np.float32)
        q_tr[:120] = rng.uniform(0.92, 0.99, size=120)
        q_tr[120:170] = rng.uniform(0.91, 0.98, size=50)
        q_tr[170:200] = rng.uniform(0.02, 0.08, size=30)
        q_tr[200:] = rng.uniform(0.01, 0.20, size=800)

        refiner = PGPLRRefiner(
            mode="paper",
            pool_mode="candidate_topk",
            tau_high=0.90,
            tau_low=0.10,
            top_k_pos=0.02,
            top_k_neg=0.05,
            untilt=False,
        )
        labels = {"CA/tr": lbl_tr.reshape(25, 40), "CA/te": lbl_tr.reshape(25, 40).copy()}
        probs = {"CA/tr": q_tr.reshape(25, 40), "CA/te": q_tr.reshape(25, 40).copy()}
        new_lbl, info = refiner.update(labels, probs, all_keys=["CA/tr", "CA/te"], pool_keys=["CA/tr"], round_idx=1)
        self.assertGreater(info["q_hi"], 0.90)
        self.assertGreater(info["q_hi"], info["q_lo"])
        upgraded = int(np.count_nonzero((lbl_tr.reshape(25, 40) == 2) & (new_lbl["CA/tr"] == 1)))
        self.assertGreater(upgraded, 0)
        self.assertLessEqual(upgraded, 20)

        d_stats = diff_stats(labels, new_lbl, probs, ["CA/tr"])
        self.assertGreater(d_stats["change_ratio"], 0.0)
        self.assertGreater(d_stats["consistency"], 0.8)

        # TemporalAccumulator + stability gating
        acc = TemporalAccumulator()
        for x in [
            np.array([[0.95, 0.95], [0.05, 0.05]], dtype=np.float32),
            np.array([[0.96, 0.55], [0.04, 0.45]], dtype=np.float32),
            np.array([[0.94, 0.98], [0.06, 0.02]], dtype=np.float32),
        ]:
            acc.update({"CA/a": x}, {"CA/a": x}, {"CA/a": x})
        _, _, mq, sq = acc.finalize()
        ref_stab = PGPLRRefiner(
            mode="paper",
            pool_mode="candidate_topk",
            tau_high=0.80,
            tau_low=0.20,
            top_k_pos=0.5,
            top_k_neg=0.5,
            untilt=False,
            stability_max_std_pos=0.05,
            stability_max_std_neg=0.05,
        )
        new_stab, info_stab = ref_stab.update(
            {"CA/a": np.array([[2, 2], [2, 2]], dtype=np.uint8)},
            mq,
            all_keys=["CA/a"],
            pool_keys=["CA/a"],
            std_map=sq,
        )
        self.assertEqual(int(new_stab["CA/a"][0, 0]), 1)
        self.assertEqual(int(new_stab["CA/a"][0, 1]), 2)
        self.assertEqual(int(new_stab["CA/a"][1, 0]), 0)
        self.assertEqual(int(new_stab["CA/a"][1, 1]), 2)
        self.assertEqual(info_stab["stability_blocked_pos"], 1)

    def test_li_threshold_and_metrics(self):
        rng = np.random.RandomState(42)
        p0 = rng.uniform(0.01, 0.15, size=(32, 32))
        p1 = rng.uniform(0.85, 0.99, size=(32, 32))
        probs = {"CA/a": np.concatenate([p0, p1], axis=0).astype(np.float32)}
        thr = li_threshold(probs, keys=["CA/a"])
        self.assertGreater(thr, 0.25)
        self.assertLess(thr, 0.65)

        gt = {"CA/a": np.concatenate([np.zeros((32, 32), dtype=np.uint8), np.ones((32, 32), dtype=np.uint8)], axis=0)}
        res = evaluate_probs_vs_gt(probs, gt, ["CA/a"], threshold=thr)
        self.assertAlmostEqual(res["pooled"]["f1"], 1.0, places=6)

        pseudo = {"CA/a": np.concatenate([np.zeros((32, 32), dtype=np.uint8), np.ones((32, 32), dtype=np.uint8)], axis=0)}
        pres = evaluate_probs_vs_pseudo(probs, pseudo, ["CA/a"], threshold=0.5)
        self.assertAlmostEqual(pres["pooled"]["f1"], 1.0, places=6)

        p_vs_gt = evaluate_pseudo_vs_gt(pseudo, gt, ["CA/a"])
        self.assertAlmostEqual(p_vs_gt["after_mask"]["pooled"]["f1"], 1.0, places=6)

    def test_end_to_end_sev1_npz_engine_with_gt(self):
        """End-to-end 64-band SE-V1 multi-region IterativeEngine smoke test (with GT)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            patch_root = tmp_path / "Patches"
            out_dir = tmp_path / "runs"

            rng = np.random.RandomState(123)
            for reg in ("CA", "HLJ"):
                rdir = patch_root / reg / "sev1"
                rdir.mkdir(parents=True, exist_ok=True)
                for i in range(6):
                    gt = np.zeros((16, 16), dtype=np.uint8)
                    gt[:5, :] = 1
                    lbl = gt.copy()
                    lbl[4:6, :] = 2
                    img = rng.uniform(0.0, 0.2, size=(64, 16, 16)).astype(np.float32)
                    img[:4, :5, :] = 0.92
                    if i == 0:
                        img[0, 0, 0] = np.nan
                    np.savez_compressed(
                        rdir / f"{reg}_sev1_r{i:04d}_c0000.npz",
                        img=img,
                        label=lbl,
                        gt=gt,
                        row=np.int32(i * 16),
                        col=np.int32(0),
                    )

            cfg = load_config(
                overrides={
                    "run_name": "smoke_sev1_v22",
                    "data": {
                        "patch_root": str(patch_root),
                        "modality": "sev1",
                        "regions": ["CA", "HLJ"],
                        "in_memory": True,
                    },
                    "model": {
                        "name": "mock_sev1",
                        "params": {"in_channels": 64, "base_channels": 64, "out_channels": 1},
                    },
                    "train": {
                        "rounds": 3,
                        "epochs": 2,
                        "final_epochs": 3,
                        "batch_size": 2,
                        "lr_schedule": "cosine",
                        "save_epoch_checkpoint": False,
                        "keep_round_models": False,
                    },
                    "refiner": {"stability": {"enabled": True, "last_k": 2}},
                    "output_dir": str(out_dir),
                }
            )
            engine = IterativeEngine(cfg, model_builder=lambda name, **kw: MockSEV1LinearModel(**kw))
            hist = engine.run()

            self.assertEqual(hist["modality"], "sev1")
            self.assertEqual(len(hist["rounds"]), 3)
            self.assertGreater(hist["final_test"]["pooled"]["f1"], 0.95)
            self.assertTrue((engine.run_dir / "models" / "final_model.pt").exists())

    def test_web_pipeline_bridge_geotiff_or_npy_gt_free_and_cancel(self):
        """Verify Web `run_apd_dl_pipeline` works on 64-band SE-V1 datasets without GT & exports weights."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_base = tmp_path / "training_data"
            weights_dir = tmp_path / "weights"
            ds_name = "2025_CA_S"

            img_dir = train_base / f"{ds_name}_image_patches"
            lbl_dir = train_base / f"{ds_name}_label_patches"
            img_dir.mkdir(parents=True)
            lbl_dir.mkdir(parents=True)

            rng = np.random.RandomState(99)
            for idx in range(4):
                lbl = np.zeros((16, 16), dtype=np.uint8)
                lbl[:6, :] = 1
                lbl[6:8, :] = 2
                img = rng.uniform(0.0, 0.2, size=(64, 16, 16)).astype(np.float32)
                img[:4, :6, :] = 0.95
                np.save(img_dir / f"image_{idx:04d}.npy", img)
                np.save(lbl_dir / f"label_{idx:04d}.npy", lbl)

            progress_msgs = []
            res = run_apd_dl_pipeline(
                dataset_name=ds_name,
                training_base_dir=str(train_base),
                weights_dir=str(weights_dir),
                arch="unet",
                rounds=3,
                epochs_per_round=2,
                final_epochs=3,
                batch_size=2,
                final_threshold="li",
                model_builder=lambda name, **kw: MockSEV1LinearModel(**kw),
                progress_callback=lambda c, t, m: progress_msgs.append(m),
            )
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["modality"], "sev1")
            self.assertEqual(res["final_metrics"]["source"], "val_pseudo")
            self.assertGreater(res["final_metrics"]["f1"], 0.90)
            self.assertTrue(Path(res["best_model_path"]).exists())
            self.assertTrue((train_base / f"{ds_name}_label_pseudo" / "label_0000.npy").exists())
            self.assertGreater(len(progress_msgs), 0)

            # Verify cancellation hook raises TrainingCancelledError cleanly
            with self.assertRaises(TrainingCancelledError):
                run_apd_dl_pipeline(
                    dataset_name=ds_name,
                    training_base_dir=str(train_base),
                    weights_dir=str(weights_dir),
                    arch="unet",
                    rounds=2,
                    epochs_per_round=2,
                    model_builder=lambda name, **kw: MockSEV1LinearModel(**kw),
                    cancel_check=lambda: True,
                )

    def test_fastapi_schema_and_task_manager_training_without_torch(self):
        """Verify FastAPI TrainingStartRequest schema & TaskManager async execution with MockSEV1LinearModel."""
        import time
        import main
        from services.task_manager import TaskManager

        req = main.TrainingStartRequest(dataset_name="CA_SEV1_DEMO")
        self.assertEqual(req.rounds, 11)
        self.assertEqual(req.epochs, 9)
        self.assertEqual(req.final_epochs, 32)
        self.assertEqual(req.lr_schedule, "cosine")
        self.assertEqual(req.pool_mode, "candidate_topk")
        self.assertEqual(req.prob_space, "q")
        self.assertEqual(req.final_threshold, "0.5")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_base = tmp_path / "training_data"
            weights_dir = tmp_path / "weights"
            npz_dir = train_base / "CA_SEV1_DEMO_npz"
            npz_dir.mkdir(parents=True)
            rng = np.random.RandomState(7)
            for i in range(4):
                lbl = np.zeros((16, 16), dtype=np.uint8)
                lbl[:5, :] = 1
                lbl[5:7, :] = 2
                img = rng.uniform(0.0, 0.2, size=(64, 16, 16)).astype(np.float32)
                img[:4, :5, :] = 0.92
                np.savez_compressed(
                    npz_dir / f"CA_SEV1_DEMO_sev1_r{i:04d}_c0000.npz",
                    img=img,
                    label=lbl,
                    gt=np.full((16, 16), 255, dtype=np.uint8),
                )

            tm = TaskManager(max_workers=1)
            try:
                tid = tm.create_task("training", "Mock APD-DL v2.2 SE-V1", owner="admin")
                tm.submit_training(
                    tid,
                    {
                        "dataset_name": "CA_SEV1_DEMO",
                        "training_base_dir": str(train_base),
                        "weights_dir": str(weights_dir),
                        "rounds": 2,
                        "epochs": 2,
                        "final_epochs": 2,
                        "batch_size": 2,
                        "model_builder": lambda name, **kw: MockSEV1LinearModel(**kw),
                    },
                )
                for _ in range(50):
                    info = tm.get_task(tid, owner="admin")
                    if info.status in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.05)
                self.assertEqual(info.status, "completed", msg=f"Task failed: {info.error}")
                self.assertEqual(info.result["modality"], "sev1")
                self.assertTrue(Path(info.result["best_model_path"]).exists())
            finally:
                tm.shutdown()

    def test_all_backend_python_files_syntax_clean_and_no_eager_torch_in_training(self):
        """AST parse every Python file in backend/ and verify `torch` was NOT imported during pure-logic tests."""
        self.assertNotIn("torch", sys.modules, "Pure-logic test suite must not trigger PyTorch import!")
        py_files = list(BACKEND_ROOT.rglob("*.py"))
        self.assertGreater(len(py_files), 15)
        for fp in py_files:
            source = fp.read_text(encoding="utf-8")
            ast.parse(source, filename=str(fp))


if __name__ == "__main__":
    unittest.main()
