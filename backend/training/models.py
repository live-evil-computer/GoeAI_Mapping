"""APD-DL v2.2 Model Registry & Adapters (SE-V1 64-channel UNet & DeepLabV3+, lazy PyTorch import)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np


class BaseModel(ABC):
    """Common interface for segmentation models in APD-DL v2.2."""

    params: Dict[str, Any]

    @abstractmethod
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
        ...

    @abstractmethod
    def predict_logits_and_proba(
        self,
        store: Any,
        keys: Sequence[str],
        batch_size: int = 16,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        ...

    @abstractmethod
    def predict_with_loss(
        self,
        store: Any,
        keys: Sequence[str],
        labels: Dict[str, np.ndarray],
        class_weights: Tuple[float, float],
        batch_size: int = 16,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], float]:
        ...

    @abstractmethod
    def save(self, path: str | Path) -> None:
        ...

    @abstractmethod
    def load(self, path: str | Path) -> None:
        ...


class _TorchSegAdapter(BaseModel):
    """Shared PyTorch segmentation training/inference loop (AMP, CosineAnnealingLR, q-space train_acc)."""

    def __init__(self, net: Any, params: Dict[str, Any], arch: str, device: str = "cpu") -> None:
        import torch

        self.arch = arch
        self.params = dict(params)
        self.device = torch.device(device)
        self.net = net.to(self.device)
        self._channels_last = False

    @staticmethod
    def _extract_rice_logit(out: Any) -> Any:
        if out.shape[1] == 1:
            return out[:, 0]
        return out[:, 1]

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
        import torch
        from training.losses import weighted_bce_torch

        self._channels_last = bool(channels_last and self.device.type == "cuda")
        if self._channels_last:
            self.net = self.net.to(memory_format=torch.channels_last)

        use_amp = bool(amp and self.device.type == "cuda")
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        scheduler = None
        if lr_schedule == "cosine" and epochs > 1:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs, eta_min=float(min_lr)
            )

        start_epoch = 1
        if resume_ckpt is not None:
            self.net.load_state_dict(resume_ckpt["model_state_dict"])
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if use_amp and resume_ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            if scheduler is not None and resume_ckpt.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            start_epoch = int(resume_ckpt["epoch"]) + 1

        w_r, w_n = class_weights
        logit_shift = math.log(max(w_r, 1e-12) / max(w_n, 1e-12))
        keys_arr = np.array(list(train_keys))
        n = len(keys_arr)

        for epoch in range(start_epoch, epochs + 1):
            self.net.train()
            ep_seed = shuffle_seed if fixed_epoch_shuffle else (shuffle_seed + round_idx * 1000 + epoch)
            perm = np.random.RandomState(ep_seed).permutation(n)

            loss_sum = 0.0
            step_cnt = 0
            train_correct = 0
            train_valid = 0

            for start in range(0, n, batch_size):
                batch_idx = perm[start : start + batch_size]
                if drop_last and len(batch_idx) < batch_size:
                    continue
                b_keys = keys_arr[batch_idx]

                x_np = np.stack([store.get(k).img for k in b_keys], axis=0)
                y_np = np.stack([labels[k] for k in b_keys], axis=0)

                x_t = torch.from_numpy(x_np).to(self.device, non_blocking=True)
                if self._channels_last:
                    x_t = x_t.to(memory_format=torch.channels_last)
                y_t = torch.from_numpy(y_np).to(self.device, dtype=torch.long, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = self.net(x_t)
                    loss = weighted_bce_torch(out, y_t, w_r, w_n)

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                loss_sum += float(loss.detach().item())
                step_cnt += 1

                with torch.no_grad():
                    z_rice = self._extract_rice_logit(out.detach().float())
                    valid = (y_t != 2)
                    if valid.any():
                        pred_q = (z_rice - logit_shift) > 0.0
                        target_bin = (y_t == 1)
                        train_correct += int((pred_q[valid] == target_bin[valid]).sum().item())
                        train_valid += int(valid.sum().item())

            if scheduler is not None:
                scheduler.step()

            avg_loss = loss_sum / max(step_cnt, 1)
            train_acc = (train_correct / train_valid) if train_valid > 0 else 0.0

            if on_epoch_end is not None:
                stop_now = on_epoch_end(
                    epoch=epoch,
                    train_loss=avg_loss,
                    train_acc=train_acc,
                    optimizer=optimizer,
                    scaler=scaler if use_amp else None,
                    scheduler=scheduler,
                )
                if stop_now:
                    break

    def predict_logits_and_proba(
        self,
        store: Any,
        keys: Sequence[str],
        batch_size: int = 16,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        import torch

        self.net.eval()
        logits_out: Dict[str, np.ndarray] = {}
        probs_out: Dict[str, np.ndarray] = {}
        key_list = list(keys)

        with torch.no_grad():
            for start in range(0, len(key_list), batch_size):
                b_keys = key_list[start : start + batch_size]
                x_np = np.stack([store.get(k).img for k in b_keys], axis=0)
                x_t = torch.from_numpy(x_np).to(self.device, non_blocking=True)
                if self._channels_last:
                    x_t = x_t.to(memory_format=torch.channels_last)

                out = self.net(x_t)
                z = self._extract_rice_logit(out).float()
                p = torch.sigmoid(z)

                z_np = z.cpu().numpy().astype(np.float32)
                p_np = p.cpu().numpy().astype(np.float32)
                for i, k in enumerate(b_keys):
                    logits_out[k] = z_np[i]
                    probs_out[k] = p_np[i]

        return logits_out, probs_out

    def predict_with_loss(
        self,
        store: Any,
        keys: Sequence[str],
        labels: Dict[str, np.ndarray],
        class_weights: Tuple[float, float],
        batch_size: int = 16,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], float]:
        import torch
        from training.losses import weighted_bce_torch

        self.net.eval()
        logits_out: Dict[str, np.ndarray] = {}
        probs_out: Dict[str, np.ndarray] = {}
        key_list = list(keys)
        w_r, w_n = class_weights
        loss_sum = 0.0
        step_cnt = 0

        with torch.no_grad():
            for start in range(0, len(key_list), batch_size):
                b_keys = key_list[start : start + batch_size]
                x_np = np.stack([store.get(k).img for k in b_keys], axis=0)
                y_np = np.stack([labels[k] for k in b_keys], axis=0)

                x_t = torch.from_numpy(x_np).to(self.device, non_blocking=True)
                if self._channels_last:
                    x_t = x_t.to(memory_format=torch.channels_last)
                y_t = torch.from_numpy(y_np).to(self.device, dtype=torch.long, non_blocking=True)

                out = self.net(x_t)
                loss = weighted_bce_torch(out, y_t, w_r, w_n)
                loss_sum += float(loss.item())
                step_cnt += 1

                z = self._extract_rice_logit(out).float()
                p = torch.sigmoid(z)
                z_np = z.cpu().numpy().astype(np.float32)
                p_np = p.cpu().numpy().astype(np.float32)
                for i, k in enumerate(b_keys):
                    logits_out[k] = z_np[i]
                    probs_out[k] = p_np[i]

        return logits_out, probs_out, loss_sum / max(step_cnt, 1)

    def save(self, path: str | Path) -> None:
        self.save_with_metadata(path)

    def save_with_metadata(self, path: str | Path, extra: Optional[Dict[str, Any]] = None) -> None:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "arch": self.arch,
            "arch_variant": "apd_dl_v2.2",
            "params": self.params,
            "state_dict": self.net.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path: str | Path) -> None:
        import torch

        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        self.net.load_state_dict(sd)

    def load_pretrained(self, path: str | Path) -> None:
        """Load either an APD-DL v2.2 checkpoint or a legacy 2-channel UNet/DeepLab state_dict for finetuning."""
        import torch

        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

        # Remap legacy UNet keys (`double_conv` -> `block`, `out_conv` channel 1 -> `head`) if needed
        remapped: Dict[str, Any] = {}
        target_sd = self.net.state_dict()
        for k, v in sd.items():
            nk = k.replace(".double_conv.", ".block.")
            if nk.startswith("out_conv."):
                nk = nk.replace("out_conv.", "head.")
                if nk in target_sd and v.shape[0] == 2 and target_sd[nk].shape[0] == 1:
                    v = v[1:2]
            if nk in target_sd and target_sd[nk].shape == v.shape:
                remapped[nk] = v
        self.net.load_state_dict(remapped, strict=False)


class UNetModel(_TorchSegAdapter):
    """APD-DL v2.2 5-level UNet wrapper (default SE-V1 64->1 logit, supports legacy 2-channel)."""

    def __init__(
        self,
        in_channels: int = 64,
        base_channels: int = 64,
        out_channels: int = 1,
        num_classes: Optional[int] = None,
        device: str = "cpu",
    ) -> None:
        from model.unet import UNetV22

        if num_classes is not None and out_channels == 1:
            out_channels = int(num_classes)
        params = {
            "in_channels": int(in_channels),
            "base_channels": int(base_channels),
            "out_channels": int(out_channels),
        }
        net = UNetV22(**params)
        super().__init__(net=net, params=params, arch="unet", device=device)


class DeepLabV3PlusModel(_TorchSegAdapter):
    """APD-DL v2.2 DeepLabV3+ wrapper for SE-V1 64-channel embeddings."""

    def __init__(
        self,
        in_channels: int = 64,
        base_channels: int = 64,
        out_channels: int = 1,
        num_classes: Optional[int] = None,
        device: str = "cpu",
    ) -> None:
        from model.deeplabv3plus import DeepLabV3Plus

        if num_classes is not None and out_channels == 1:
            out_channels = int(num_classes)
        params = {
            "in_channels": int(in_channels),
            "base_channels": int(base_channels),
            "out_channels": int(out_channels),
        }
        net = DeepLabV3Plus(in_channels=int(in_channels), num_classes=int(out_channels))
        super().__init__(net=net, params=params, arch="deeplabv3", device=device)


def build_model(name: str, **kwargs: Any) -> BaseModel:
    key = name.lower()
    if key == "unet":
        return UNetModel(**kwargs)
    if key in ("deeplabv3", "deeplabv3plus"):
        return DeepLabV3PlusModel(**kwargs)
    raise ValueError(f"Unknown model name: {name!r}. Supported: ['unet', 'deeplabv3']")
