"""Modular V4 plug-and-play SpecialistRegistry over a frozen telemetry encoder."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import CLASSES


class SpecialistHead(nn.Module):
    """Independent ~100K-param one-vs-rest binary specialist over frozen encoder embeddings."""

    def __init__(self, hidden_size: int, width: int = 128, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.width = int(width)
        self.net = nn.Sequential(
            nn.Linear(self.hidden_size, self.width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.width, 1),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.net(embeddings).squeeze(-1)


class SpecialistRegistry:
    """
    Zero-forget registry of plug-and-play specialist heads.
    Each specialist trains independently on frozen encoder embeddings (h in R^D),
    calibrates its threshold strictly on held-out training benign (cal_benign),
    and saves/loads as an isolated <name>.pt + <name>.json pair.
    """

    def __init__(self, hidden_size: int, width: int = 128, device: str = "cpu"):
        self.hidden_size = int(hidden_size)
        self.width = int(width)
        self.device = device
        self.heads: Dict[str, SpecialistHead] = {}
        self.thresholds: Dict[str, float] = {}
        self.meta: Dict[str, dict] = {}

    def names(self) -> Tuple[str, ...]:
        return tuple(self.heads.keys())

    def register(
        self,
        name: str,
        head: SpecialistHead,
        threshold: float,
        family: Optional[str] = None,
        meta: Optional[dict] = None,
    ) -> None:
        self.heads[name] = head.to(self.device).eval()
        self.thresholds[name] = float(threshold)
        info = dict(meta or {})
        info.setdefault("family", family or name)
        info["hidden_size"] = head.hidden_size
        info["width"] = head.width
        info["threshold"] = float(threshold)
        self.meta[name] = info

    def fit_specialist(
        self,
        name: str,
        emb_pos: np.ndarray,
        emb_neg: np.ndarray,
        emb_cal_benign: np.ndarray,
        *,
        family: Optional[str] = None,
        cal_q: float = 0.9985,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        seed: int = 42,
    ) -> dict:
        """Train one isolated specialist head without modifying any other head or backbone."""
        if len(emb_pos) == 0 or len(emb_neg) == 0 or len(emb_cal_benign) == 0:
            raise ValueError(f"Specialist {name!r} requires non-empty pos, neg, and cal_benign embeddings")

        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        head = SpecialistHead(self.hidden_size, width=self.width).to(self.device)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

        x_pos = np.asarray(emb_pos, dtype=np.float32)
        x_neg = np.asarray(emb_neg, dtype=np.float32)
        half = max(1, int(batch_size) // 2)
        steps_per_epoch = max(1, int(np.ceil(max(len(x_pos), min(len(x_neg), len(x_pos) * 4)) / half)))

        head.train()
        last_loss = 0.0
        for _ in range(int(epochs)):
            ep_loss = 0.0
            for _ in range(steps_per_epoch):
                pi = rng.integers(0, len(x_pos), size=half)
                ni = rng.integers(0, len(x_neg), size=half)
                xb = np.concatenate([x_pos[pi], x_neg[ni]], axis=0)
                yb = np.concatenate([np.ones(half, dtype=np.float32), np.zeros(half, dtype=np.float32)], axis=0)
                xt = torch.from_numpy(xb).to(self.device)
                yt = torch.from_numpy(yb).to(self.device)
                opt.zero_grad(set_to_none=True)
                logits = head(xt)
                loss = F.binary_cross_entropy_with_logits(logits, yt)
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
            last_loss = ep_loss / steps_per_epoch

        head.eval()
        cal_scores = self._score_head(head, emb_cal_benign, batch_size=max(512, batch_size))
        thr = float(np.quantile(cal_scores, float(cal_q), method="higher"))
        cal_far = float((cal_scores >= thr).mean())
        info = {
            "family": family or name,
            "cal_q": float(cal_q),
            "cal_far": round(cal_far, 6),
            "n_pos": int(len(x_pos)),
            "n_neg": int(len(x_neg)),
            "n_cal_benign": int(len(emb_cal_benign)),
            "final_loss": round(last_loss, 5),
        }
        self.register(name, head, thr, family=family or name, meta=info)
        return self.meta[name]

    @torch.no_grad()
    def _score_head(self, head: SpecialistHead, embeddings: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        arr = np.asarray(embeddings, dtype=np.float32)
        outs = []
        for s in range(0, len(arr), batch_size):
            xt = torch.from_numpy(arr[s:s + batch_size]).to(self.device)
            outs.append(head(xt).float().cpu().numpy())
        return np.concatenate(outs, axis=0) if outs else np.empty((0,), dtype=np.float32)

    @torch.no_grad()
    def score_all(self, embeddings: np.ndarray, batch_size: int = 1024) -> Dict[str, np.ndarray]:
        return {name: self._score_head(head, embeddings, batch_size=batch_size) for name, head in self.heads.items()}

    def predict(
        self,
        embeddings: np.ndarray,
        *,
        base_probs: Optional[np.ndarray] = None,
        global_thr: Optional[float] = None,
        classes: Sequence[str] = CLASSES,
        spec_scores_override: Optional[Mapping[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        """
        Combine frozen base model probabilities (optional) with all registered specialists.
        Returns (flag, pred_family, spec_scores, max_margin).
        """
        n = len(embeddings) if spec_scores_override is None else len(next(iter(spec_scores_override.values())))
        spec_scores = dict(spec_scores_override) if spec_scores_override is not None else self.score_all(embeddings)

        if base_probs is not None and global_thr is not None:
            ib = list(classes).index("benign")
            g_flag = (1.0 - base_probs[:, ib]) >= float(global_thr)
            att = base_probs.copy()
            att[:, ib] = -1.0
            pred_fam = np.asarray(classes)[att.argmax(axis=1)]
        else:
            g_flag = np.zeros(n, dtype=bool)
            pred_fam = np.full(n, "benign", dtype=object)

        flag = g_flag.copy()
        best_margin = np.full(n, -1e9, dtype=np.float64)
        for name, scores in spec_scores.items():
            thr = self.thresholds[name]
            fam = self.meta[name].get("family", name)
            sf = scores >= thr
            margin = scores - thr
            override = (~g_flag) & sf & (margin > best_margin)
            pred_fam = np.where(override, fam, pred_fam)
            best_margin = np.where(override, margin, best_margin)
            flag |= sf

        pred_fam = np.where(flag, pred_fam, "benign")
        return flag, pred_fam, spec_scores, best_margin

    def save_specialist(self, directory: str | Path, name: str) -> Tuple[Path, Path]:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        pt_path = out / f"{name}.pt"
        meta_path = out / f"{name}.json"
        torch.save(self.heads[name].state_dict(), pt_path)
        meta_path.write_text(json.dumps(self.meta[name], indent=2))
        return pt_path, meta_path

    def save_all(self, directory: str | Path) -> list[str]:
        saved = []
        for name in self.heads:
            self.save_specialist(directory, name)
            saved.append(name)
        return saved

    @classmethod
    def load_dir(cls, directory: str | Path, device: str = "cpu") -> "SpecialistRegistry":
        d = Path(directory)
        metas = sorted(d.glob("*.json"))
        if not metas:
            raise FileNotFoundError(f"No specialist *.json metadata found in {d}")
        first = json.loads(metas[0].read_text())
        reg = cls(hidden_size=int(first["hidden_size"]), width=int(first.get("width", 128)), device=device)
        for mp in metas:
            name = mp.stem
            pt_path = d / f"{name}.pt"
            if not pt_path.exists():
                continue
            info = json.loads(mp.read_text())
            head = SpecialistHead(int(info["hidden_size"]), width=int(info.get("width", 128)))
            head.load_state_dict(torch.load(pt_path, map_location=device, weights_only=True))
            reg.register(name, head, float(info["threshold"]), family=info.get("family", name), meta=info)
        return reg


def aggregate_c2_session_scores(
    src_ips: Sequence[str],
    dst_ips: Sequence[str],
    timestamps: Sequence[float],
    scores: np.ndarray,
    threshold: float,
    *,
    dst_ports: Optional[Sequence[int]] = None,
    seed_threshold: Optional[float] = None,
    window_s: float = 600.0,
    min_hits: int = 2,
    boost: float = 2.5,
) -> np.ndarray:
    """
    Causal host-peer session aggregation for low-and-slow / edr_seen=0 C2 beacons.
    Strictly past-or-current (zero future leakage): once a (src_ip, dst_ip[, dst_port])
    session has accumulated >= min_hits high-confidence seed hits (>= seed_threshold)
    inside the trailing window_s seconds, subsequent flows in that active session receive
    +boost to their specialist score.
    """
    n = len(scores)
    out = np.asarray(scores, dtype=np.float64).copy()
    if n == 0:
        return out
    s_thr = float(threshold if seed_threshold is None else seed_threshold)
    ts_arr = np.asarray(timestamps, dtype=np.float64)
    order = np.argsort(ts_arr, kind="mergesort")
    active_hits: Dict[Tuple, deque] = {}

    for idx in order:
        key = (
            (str(src_ips[idx]), str(dst_ips[idx]), int(dst_ports[idx]))
            if dst_ports is not None
            else (str(src_ips[idx]), str(dst_ips[idx]))
        )
        t = float(ts_arr[idx])
        q = active_hits.setdefault(key, deque())
        while q and (t - q[0]) > window_s:
            q.popleft()
        prior_hits = len(q)
        if out[idx] >= s_thr:
            q.append(t)
        elif prior_hits >= min_hits:
            out[idx] = max(out[idx] + float(boost), float(threshold))
    return out
