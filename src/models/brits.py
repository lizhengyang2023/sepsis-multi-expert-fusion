from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureRegression(nn.Module):
    """Estimate each feature from the others (diagonal zeroed)."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_features, n_features))
        self.bias = nn.Parameter(torch.zeros(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D)
        w = self.weight.clone()
        w.fill_diagonal_(0.0)
        return F.linear(x, w, self.bias)


class RITS(nn.Module):
    """Unidirectional recurrent imputation (causal)."""

    def __init__(self, n_features: int, hid_dim: int = 64) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.hid_dim = int(hid_dim)
        self.feat_reg = FeatureRegression(n_features)
        self.hist_reg = nn.Linear(hid_dim, n_features)
        self.comb = nn.Linear(2 * n_features, n_features)
        self.decay_x = nn.Linear(n_features, n_features)
        self.decay_h = nn.Linear(n_features, hid_dim)
        self.gru = nn.GRUCell(n_features * 2, hid_dim)

    def _gamma(self, linear: nn.Linear, delta: torch.Tensor) -> torch.Tensor:
        return torch.exp(-torch.relu(linear(delta)))

    def forward(
        self,
        values: torch.Tensor,
        masks: torch.Tensor,
        deltas: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        values/masks/deltas: (B, T, D), masks in {0,1}, deltas ≥ 0.
        Returns imputations ``x_c`` (B,T,D) and per-step reconstruction loss terms.
        """
        bsz, t_len, n_feat = values.shape
        device = values.device
        h = torch.zeros(bsz, self.hid_dim, device=device, dtype=values.dtype)
        x_c_list: list[torch.Tensor] = []
        x_hat_list: list[torch.Tensor] = []
        hist_list: list[torch.Tensor] = []
        feat_list: list[torch.Tensor] = []
        loss_steps: list[torch.Tensor] = []

        for t in range(t_len):
            x_t = values[:, t]
            m_t = masks[:, t]
            d_t = deltas[:, t]

            gamma_x = self._gamma(self.decay_x, d_t)
            gamma_h = self._gamma(self.decay_h, d_t)
            h = h * gamma_h

            x_h_raw = self.hist_reg(h)
            x_h = torch.where(m_t > 0.5, x_t, x_h_raw)  # observed keep true for feature reg input
            # For feature regression, use observed ∪ hist estimate
            x_tmp = torch.where(m_t > 0.5, x_t, x_h_raw)
            x_f = self.feat_reg(x_tmp)
            x_c_hat = self.comb(torch.cat([x_h, x_f], dim=-1))
            # Final imputation: observed unchanged
            x_c = torch.where(m_t > 0.5, x_t, x_c_hat)

            # Reconstruction loss on observed cells
            abs_err = torch.abs(x_t - x_c_hat) * m_t
            denom = m_t.sum(dim=-1).clamp_min(1.0)
            loss_steps.append(abs_err.sum(dim=-1) / denom)

            # GRU input: imputed values + mask
            x_input = torch.cat([x_c * gamma_x, m_t], dim=-1)
            h = self.gru(x_input, h)

            x_c_list.append(x_c)
            x_hat_list.append(x_c_hat)
            hist_list.append(x_h_raw)
            feat_list.append(x_f)

        return {
            "imputations": torch.stack(x_c_list, dim=1),
            "estimates": torch.stack(x_hat_list, dim=1),
            "hist_est": torch.stack(hist_list, dim=1),
            "feat_est": torch.stack(feat_list, dim=1),
            "step_loss": torch.stack(loss_steps, dim=1),  # (B, T)
        }


class BRITS(nn.Module):
    """Bidirectional training wrapper; inference uses forward RITS only."""

    def __init__(self, n_features: int = 34, hid_dim: int = 64) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.hid_dim = int(hid_dim)
        self.rits_f = RITS(n_features, hid_dim)
        self.rits_b = RITS(n_features, hid_dim)

    def forward(
        self,
        values: torch.Tensor,
        masks: torch.Tensor,
        deltas: torch.Tensor,
        *,
        bidirectional: bool = True,
    ) -> dict[str, torch.Tensor]:
        out_f = self.rits_f(values, masks, deltas)
        if not bidirectional:
            disagree = torch.abs(out_f["hist_est"] - out_f["feat_est"])
            return {
                "imputations": out_f["imputations"],
                "estimates": out_f["estimates"],
                "hist_est": out_f["hist_est"],
                "feat_est": out_f["feat_est"],
                "disagree": disagree,
                "loss": out_f["step_loss"].mean(),
                "loss_f": out_f["step_loss"].mean(),
                "loss_b": values.new_tensor(0.0),
                "loss_consistency": values.new_tensor(0.0),
            }

        values_b = torch.flip(values, dims=[1])
        masks_b = torch.flip(masks, dims=[1])
        # Reverse-time deltas: approximate with flipped forward deltas
        deltas_b = torch.flip(deltas, dims=[1])
        out_b = self.rits_b(values_b, masks_b, deltas_b)
        imp_b = torch.flip(out_b["imputations"], dims=[1])
        est_b = torch.flip(out_b["estimates"], dims=[1])
        step_b = torch.flip(out_b["step_loss"], dims=[1])

        imp = (out_f["imputations"] + imp_b) * 0.5
        consistency = torch.mean(torch.abs(out_f["imputations"] - imp_b))
        loss_f = out_f["step_loss"].mean()
        loss_b = step_b.mean()
        loss = loss_f + loss_b + consistency
        return {
            "imputations": imp,
            "estimates": (out_f["estimates"] + est_b) * 0.5,
            "loss": loss,
            "loss_f": loss_f,
            "loss_b": loss_b,
            "loss_consistency": consistency,
        }

    def impute_causal(
        self,
        values: torch.Tensor,
        masks: torch.Tensor,
        deltas: torch.Tensor,
    ) -> torch.Tensor:
        """Forward-only imputations (B,T,D); causal w.r.t. time."""
        return self.impute_causal_detailed(values, masks, deltas)["imputations"]

    def impute_causal_detailed(
        self,
        values: torch.Tensor,
        masks: torch.Tensor,
        deltas: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward-only dict with imputations and |hist−feat| disagree (z-space)."""
        self.eval()
        with torch.no_grad():
            out = self.rits_f(values, masks, deltas)
        disagree = torch.abs(out["hist_est"] - out["feat_est"])
        return {
            "imputations": out["imputations"],
            "estimates": out["estimates"],
            "hist_est": out["hist_est"],
            "feat_est": out["feat_est"],
            "disagree": disagree,
        }

    def get_config(self) -> dict[str, Any]:
        return {"n_features": self.n_features, "hid_dim": self.hid_dim}
