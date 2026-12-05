from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from data.physionet2019.constants import DYNAMIC_COLS
from data.physionet2019.features import compute_delta_t
from data.physionet2019.records import PatientRecord
from features.stay_level import _never_observed_yet
from models.brits import BRITS


N_DYNAMIC = len(DYNAMIC_COLS)


def _resolve_col_indices(col_indices: Sequence[int] | None) -> np.ndarray:
    if col_indices is None:
        return np.arange(N_DYNAMIC, dtype=np.int32)
    idx = np.asarray(list(col_indices), dtype=np.int32)
    if idx.ndim != 1 or idx.size == 0:
        raise ValueError("col_indices must be a non-empty 1-d sequence")
    if np.any(idx < 0) or np.any(idx >= N_DYNAMIC):
        raise ValueError(f"col_indices out of range for {N_DYNAMIC} dynamic columns")
    if len(np.unique(idx)) != idx.size:
        raise ValueError("col_indices must be unique")
    return idx


def _as_obs_matrix(
    record: PatientRecord,
    *,
    col_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (values_nan, mask, delta_t) with NaN on missing cells.

    When ``col_indices`` is set, all three arrays are sliced to those columns.
    """
    mask = np.asarray(record.mask, dtype=np.float32)
    values = np.asarray(record.values, dtype=np.float32)
    delta = np.asarray(record.delta_t, dtype=np.float32)
    vals = np.where(mask > 0.5, values, np.nan).astype(np.float32)
    cols = _resolve_col_indices(col_indices)
    if cols.size != N_DYNAMIC or not np.array_equal(cols, np.arange(N_DYNAMIC)):
        vals = vals[:, cols]
        mask = mask[:, cols]
        delta = delta[:, cols]
    return vals, mask, delta


def _normalize(
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    out = (values - mean[None, :]) / std[None, :]
    out = np.where(np.isfinite(values), out, 0.0).astype(np.float32)
    return out


def _denormalize(
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (values * std[None, :] + mean[None, :]).astype(np.float32)


class _StayDataset(Dataset):
    def __init__(
        self,
        records: Sequence[PatientRecord],
        mean: np.ndarray,
        std: np.ndarray,
        *,
        max_len: int | None = 72,
        drop_obs_p: float = 0.15,
        seed: int = 0,
        col_indices: Sequence[int] | None = None,
    ) -> None:
        self.mean = mean
        self.std = std
        self.max_len = max_len
        self.drop_obs_p = float(drop_obs_p)
        self.rng = np.random.default_rng(seed)
        self.col_indices = _resolve_col_indices(col_indices)
        self.items: list[tuple[np.ndarray, np.ndarray]] = []
        for rec in records:
            vals, mask, _delta = _as_obs_matrix(rec, col_indices=self.col_indices)
            if max_len is not None and vals.shape[0] > max_len:
                # random contiguous crop for long stays
                start = int(self.rng.integers(0, vals.shape[0] - max_len + 1))
                vals = vals[start : start + max_len]
                mask = mask[start : start + max_len]
            self.items.append((vals, mask))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vals, mask = self.items[idx]
        # Optional extra drop of observed cells (imputation training signal).
        # Δt must match the mask the network sees (hours since last *visible*
        # observation), including after artificial drops — not the raw-record Δt.
        train_mask = mask.copy()
        if self.drop_obs_p > 0:
            drop = (self.rng.random(mask.shape) < self.drop_obs_p) & (mask > 0.5)
            train_mask = np.where(drop, 0.0, mask).astype(np.float32)
        train_delta = compute_delta_t(train_mask)
        x = _normalize(vals, self.mean, self.std)
        # targets keep all originally observed positions
        target_mask = mask
        return (
            torch.from_numpy(x),
            torch.from_numpy(train_mask),
            torch.from_numpy(train_delta.astype(np.float32)),
            torch.from_numpy(target_mask),
        )


def _collate_pad(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = [b[0].shape[0] for b in batch]
    max_t = max(lengths)
    bsz = len(batch)
    d = batch[0][0].shape[1]
    values = torch.zeros(bsz, max_t, d)
    masks = torch.zeros(bsz, max_t, d)
    deltas = torch.zeros(bsz, max_t, d)
    target_masks = torch.zeros(bsz, max_t, d)
    length_t = torch.zeros(bsz, dtype=torch.long)
    for i, (x, m, dlt, tm) in enumerate(batch):
        t = x.shape[0]
        values[i, :t] = x
        masks[i, :t] = m
        deltas[i, :t] = dlt
        target_masks[i, :t] = tm
        length_t[i] = t
    return values, masks, deltas, target_masks, length_t


@dataclass
class BritsCompletion:
    """Trainable BRITS completer with causal decode + never-observed NaN policy.

    ``col_indices`` selects a dynamic-column subspace (e.g. vitals only). When
    set, ``complete`` returns ``(T, len(col_indices))`` rather than ``(T, 34)``.
    """

    hid_dim: int = 64
    max_len: int = 72
    drop_obs_p: float = 0.15
    epochs: int = 5
    batch_size: int = 32
    lr: float = 1e-3
    device: str = "cpu"
    seed: int = 0
    col_indices: Sequence[int] | None = None

    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    model_: BRITS | None = None

    def _cols(self) -> np.ndarray:
        return _resolve_col_indices(self.col_indices)

    def _n_features(self) -> int:
        return int(self._cols().size)

    def fit(self, records: Sequence[PatientRecord], *, show_progress: bool = True) -> "BritsCompletion":
        cols = self._cols()
        n_feat = int(cols.size)
        # Column mean/std on observed cells only (hospital A)
        sums = np.zeros(n_feat, dtype=np.float64)
        sq = np.zeros(n_feat, dtype=np.float64)
        cnt = np.zeros(n_feat, dtype=np.float64)
        for rec in records:
            vals, mask, _ = _as_obs_matrix(rec, col_indices=cols)
            obs = mask > 0.5
            for j in range(n_feat):
                col = vals[obs[:, j], j]
                if col.size == 0:
                    continue
                sums[j] += float(col.sum())
                sq[j] += float(np.square(col).sum())
                cnt[j] += float(col.size)
        mean = np.zeros(n_feat, dtype=np.float32)
        std = np.ones(n_feat, dtype=np.float32)
        for j in range(n_feat):
            if cnt[j] < 2:
                continue
            mean[j] = float(sums[j] / cnt[j])
            var = max(sq[j] / cnt[j] - mean[j] ** 2, 1e-6)
            std[j] = float(np.sqrt(var))
        self.mean_ = mean
        self.std_ = std

        device = torch.device(self.device)
        torch.manual_seed(self.seed)
        model = BRITS(n_features=n_feat, hid_dim=self.hid_dim).to(device)
        ds = _StayDataset(
            records,
            mean,
            std,
            max_len=self.max_len,
            drop_obs_p=self.drop_obs_p,
            seed=self.seed,
            col_indices=cols,
        )
        loader = DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=_collate_pad,
            num_workers=0,
        )
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        model.train()
        for epoch in range(int(self.epochs)):
            total = 0.0
            n_batches = 0
            for values, masks, deltas, target_masks, lengths in loader:
                values = values.to(device)
                masks = masks.to(device)
                deltas = deltas.to(device)
                target_masks = target_masks.to(device)
                opt.zero_grad(set_to_none=True)
                out = model(values, masks, deltas, bidirectional=True)
                # Re-weight reconstruction using *original* observed targets
                est = out["estimates"]
                abs_err = torch.abs(values - est) * target_masks
                # ignore padded timesteps
                time_mask = torch.zeros_like(target_masks[:, :, :1])
                for i, L in enumerate(lengths.tolist()):
                    time_mask[i, :L] = 1.0
                abs_err = abs_err * time_mask
                denom = (target_masks * time_mask).sum().clamp_min(1.0)
                recon = abs_err.sum() / denom
                loss = recon + out["loss_consistency"]
                loss.backward()
                nn_utils_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                _ = nn_utils_clip
                opt.step()
                total += float(loss.item())
                n_batches += 1
            if show_progress:
                print(
                    f"[brits] epoch {epoch + 1}/{self.epochs} loss={total / max(n_batches, 1):.4f}",
                    flush=True,
                )
        self.model_ = model.cpu()
        self.model_.eval()
        return self

    def _ensure_fitted(self) -> tuple[BRITS, np.ndarray, np.ndarray]:
        if self.model_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("BritsCompletion.fit (or load) must run before complete()")
        return self.model_, self.mean_, self.std_

    def complete_with_disagree(
        self, record: PatientRecord, *, device: str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (completed, |hist−feat| disagree in z-space) for this subspace.

        Shapes are ``(T, n_features)`` where ``n_features`` is 34 by default or
        ``len(col_indices)`` when a subspace is configured.

        Disagree is causal forward-RITS internal disagreement (normalized space).
        Never-observed-yet cells stay NaN in completed; their disagree is kept
        but will be zeroed by trust = impute_mask × disagree downstream.
        """
        model, mean, std = self._ensure_fitted()
        cols = self._cols()
        vals, mask, delta = _as_obs_matrix(record, col_indices=cols)
        x = _normalize(vals, mean, std)
        dlt = np.nan_to_num(delta, nan=0.0).astype(np.float32)
        dev = torch.device(device or self.device)
        model = model.to(dev)
        with torch.no_grad():
            xt = torch.from_numpy(x[None]).to(dev)
            mt = torch.from_numpy(mask[None]).to(dev)
            dt = torch.from_numpy(dlt[None]).to(dev)
            detail = model.impute_causal_detailed(xt, mt, dt)
            imp = detail["imputations"][0].cpu().numpy()
            disagree = detail["disagree"][0].cpu().numpy().astype(np.float32)
        decoded = _denormalize(imp, mean, std)
        out = np.where(mask > 0.5, vals, decoded).astype(np.float32)
        never = _never_observed_yet(mask)
        out = np.where(never, np.nan, out).astype(np.float32)
        return out, disagree

    def complete(self, record: PatientRecord, *, device: str | None = None) -> np.ndarray:
        """Return completed dynamics for this subspace; never-observed-yet → NaN; causal."""
        filled, _ = self.complete_with_disagree(record, device=device)
        return filled

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        model, mean, std = self._ensure_fitted()
        cols = self._cols()
        payload = {
            "hid_dim": self.hid_dim,
            "max_len": self.max_len,
            "drop_obs_p": self.drop_obs_p,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "seed": self.seed,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "n_features": int(cols.size),
            "col_indices": cols.tolist(),
        }
        torch.save(
            {"config": payload, "state_dict": model.state_dict()},
            path,
        )
        meta = path.with_suffix(".json")
        meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> "BritsCompletion":
        path = Path(path)
        blob = torch.load(path, map_location="cpu", weights_only=False)
        cfg: dict[str, Any] = dict(blob["config"])
        col_indices = cfg.get("col_indices")
        n_features = int(cfg.get("n_features", N_DYNAMIC))
        if col_indices is None:
            # Backward compatible full-34 checkpoints
            if n_features != N_DYNAMIC:
                raise ValueError(
                    f"checkpoint n_features={n_features} without col_indices; "
                    f"expected {N_DYNAMIC}"
                )
            resolved_cols: Sequence[int] | None = None
        else:
            resolved_cols = [int(i) for i in col_indices]
            if len(resolved_cols) != n_features:
                raise ValueError(
                    f"checkpoint col_indices length {len(resolved_cols)} != n_features {n_features}"
                )
        obj = cls(
            hid_dim=int(cfg.get("hid_dim", 64)),
            max_len=int(cfg.get("max_len", 72)),
            drop_obs_p=float(cfg.get("drop_obs_p", 0.15)),
            epochs=int(cfg.get("epochs", 5)),
            batch_size=int(cfg.get("batch_size", 32)),
            lr=float(cfg.get("lr", 1e-3)),
            seed=int(cfg.get("seed", 0)),
            device=device,
            col_indices=resolved_cols,
        )
        obj.mean_ = np.asarray(cfg["mean"], dtype=np.float32)
        obj.std_ = np.asarray(cfg["std"], dtype=np.float32)
        model = BRITS(n_features=n_features, hid_dim=obj.hid_dim)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        obj.model_ = model
        return obj
