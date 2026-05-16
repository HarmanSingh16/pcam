"""
Retrieval-first precision agent.

This adapter stays close to identity precision on ambiguous corrupted queries
and applies modest target-conditioned coordinate reliability only when the
top retrieved pattern is clearly separated from its nearest competitor.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from adapter import Adapter


class Engine(Adapter):
    def __init__(self,
                 stored_patterns: np.ndarray,
                 model_params: dict[str, Any]) -> None:
        self.X = np.asarray(stored_patterns, dtype=np.float64)
        self.K, self.N = self.X.shape

        self.beta = float(model_params.get("beta", 8.0))
        self.pi_min = float(model_params["pi_min"])
        self.pi_max = float(model_params["pi_max"])

        self.abs_X = np.abs(self.X)
        self.sign_X = np.sign(self.X)

        self.softmax_beta = self.beta
        self.margin_center = 0.035
        self.margin_scale = 35.0
        self.min_gate = 0.0
        self.max_gate = 0.65
        self.identity_weight_floor = 0.35
        self.target_floor = 0.08
        self.query_floor = 0.08
        self.contrast_strength = 0.65
        self.max_raw_deviation = 1.5

    def _pattern_weights(self, q: np.ndarray) -> np.ndarray:
        z = self.softmax_beta * (self.X @ q)
        z = z - np.max(z)
        w = np.exp(z)
        return w / np.sum(w)

    def predict_precision(self, corrupted_query: np.ndarray) -> np.ndarray:
        q = np.asarray(corrupted_query, dtype=np.float64).reshape(self.N)
        q_norm = q / max(np.linalg.norm(q), 1e-12)
        sims = self.X @ q_norm

        if self.K >= 2:
            top = np.argsort(sims)[-2:]
            second_idx, best_idx = int(top[0]), int(top[1])
            margin = float(sims[best_idx] - sims[second_idx])
            gate_raw = 1.0 / (1.0 + np.exp(-self.margin_scale *
                                            (margin - self.margin_center)))
            gate = self.min_gate + (self.max_gate - self.min_gate) * gate_raw
        else:
            best_idx = 0
            gate = 0.5 * self.max_gate

        w = self._pattern_weights(q_norm)
        target = w @ self.X
        abs_target = np.abs(target)

        abs_q = np.abs(q)
        q_scale = np.percentile(abs_q, 85) + 1e-12
        query_evidence = np.clip(abs_q / q_scale, 0.0, 1.0)
        query_factor = self.query_floor + (1.0 - self.query_floor) * query_evidence

        target_factor = abs_target + self.target_floor
        target_factor = target_factor / max(float(np.mean(target_factor)), 1e-12)

        agreement = np.maximum(q * target, 0.0)
        agreement = agreement / (np.percentile(agreement, 85) + 1e-12)
        agreement = np.clip(agreement, 0.0, 1.0)
        agreement_factor = 0.75 + 0.25 * agreement

        pi_retrieval = query_factor * target_factor * agreement_factor
        pi_retrieval = pi_retrieval / max(float(np.mean(pi_retrieval)), 1e-12)

        if self.K > 1:
            competitor_abs = np.mean(np.delete(self.abs_X, best_idx, axis=0), axis=0)
            contrast = self.abs_X[best_idx] / (competitor_abs + self.target_floor)
            contrast = contrast / max(float(np.mean(contrast)), 1e-12)
            contrast = np.clip(contrast, 0.5, 2.0)
            contrast_gate = self.contrast_strength * gate
            pi_retrieval = ((1.0 - contrast_gate) * pi_retrieval +
                            contrast_gate * contrast * pi_retrieval)
            pi_retrieval = pi_retrieval / max(float(np.mean(pi_retrieval)), 1e-12)

        pi = (1.0 - gate) * np.ones(self.N) + gate * pi_retrieval
        pi = np.clip(pi, 1.0 / self.max_raw_deviation, self.max_raw_deviation)

        pi = np.asarray(pi, dtype=np.float64).reshape(self.N)
        if not np.all(np.isfinite(pi)) or np.mean(pi) <= 1e-12:
            return np.ones(self.N)
        return np.maximum(pi, self.pi_min)
