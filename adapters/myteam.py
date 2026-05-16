"""
Adaptive hybrid precision controller for PCAM.

The adapter uses inverse-gradient precision for corrupted retrieval queries and
precomputed Hessian-aware diagonal precision for near-clean anisotropy probes.
All expensive geometry work happens during construction; query-time prediction
is a single vector computation.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from adapter import Adapter
from pcam_model import PCAMModel


class Engine(Adapter):
    """Hybrid PCAM precision controller with precomputed anisotropic precisions."""

    # Key architectural parameters and numerical safeguards

    # Cosine similarity threshold: above this, use precomputed aniso precision
    NEAR_CLEAN_THRESHOLD: float = 0.85

    # Regularization term for inverse-gradient precision
    GRADIENT_REG: float = 0.01

    # Eigenvalue floor for numerical stability
    EIG_FLOOR: float = 1e-9

    # Precision floor to avoid division by zero in sqrt
    PI_FLOOR: float = 1e-12

    # Gradient descent parameters for aniso precision refinement
    GD_LEARNING_RATE: float = 0.05
    GD_EPSILON: float = 1e-4
    
    GD_MAX_ITERS: int = 40
    GD_LR_DECAY: float = 0.7
    GD_LR_MIN: float = 1e-4

    # Maximum number of bottom eigenvectors to boost
    MAX_BOOST_EIGVECS: int = 8

    # Boost weight cap
    MAX_BOOST_WEIGHT: float = 10.0

    # Alpha values for boost candidates
    BOOST_ALPHAS: tuple[float, ...] = (0.3, 0.5, 1.0, 2.0, 3.0, 5.0)

    # Power values for effective-eigenvalue candidates
    EFF_POWERS: tuple[float, ...] = (0.5, 1.0, 1.5)

    def __init__(self,
                 stored_patterns: np.ndarray,
                 model_params: dict[str, Any]) -> None:
        """Initialize the controller and precompute per-pattern aniso precision.

        Stored patterns are converted to float64 and row-normalized so dot
        products against normalized queries are cosine similarities. Zero rows
        are left unchanged by replacing near-zero norms with one.
        """
        # Offline construction: ingest and row-normalize stored patterns
        self.X = np.asarray(stored_patterns, dtype=np.float64)
        norms = np.linalg.norm(self.X, axis=1, keepdims=True)
        norms = np.where(norms < self.PI_FLOOR, 1.0, norms)
        self.X = self.X / norms
        self.K, self.N = self.X.shape

        # Offline construction: initialize the underlying PCAM model
        self.model = PCAMModel(
            self.X,
            R=model_params.get("R", None),
            eta=model_params.get("eta", 0.5),
            beta=model_params.get("beta", 8.0),
            dt=model_params.get("dt", 0.01),
            T_max=model_params.get("T_max", 3000),
            tol=model_params.get("tol", 1e-6),
            T_in=model_params.get("T_in", 100),
            pi_min=model_params.get("pi_min", 0.1),
            pi_max=model_params.get("pi_max", 10.0),
        )
        self.pi_min = float(model_params.get("pi_min", 0.1))
        self.pi_max = float(model_params.get("pi_max", 10.0))

        # Offline construction: cache Hessian-aware precision for each memory
        self._aniso_pi = {
            idx: self._precompute_aniso_pi(idx) for idx in range(self.K)
        }

    def _project(self, pi: np.ndarray) -> np.ndarray:
        """Project a precision vector to model bounds with unit mean."""
        # Projection safeguard: enforce precision bounds and unit mean
        return self.model.clip_and_normalise(pi)

    def _spread_of(self, pi: np.ndarray, H: np.ndarray) -> float:
        """Return condition number of the precision-weighted Hessian.

        H must be pre-symmetrized by the caller. The diagonal precision scaling
        preserves symmetry, so no extra symmetrization is performed here.
        """
        # Hessian geometry scoring: spread of diag(sqrt(pi)) H diag(sqrt(pi))
        pi_sqrt = np.sqrt(np.clip(pi, self.PI_FLOOR, None))
        S = (pi_sqrt[:, None] * H) * pi_sqrt[None, :]
        eigs = np.linalg.eigvalsh(S)
        eigs = eigs[eigs > self.EIG_FLOOR]
        if len(eigs) < 2:
            return float("inf")
        return float(eigs[-1] / eigs[0])

    def _generate_candidates(self, H: np.ndarray, eigs: np.ndarray, V: np.ndarray) -> list[np.ndarray]:
        """Generate diagonal-inverse, effective-eigenvalue, and boost candidates."""
        # Candidate generation: heuristic precision vectors from Hessian eigensystem
        candidates: list[np.ndarray] = []

        # Diagonal-inverse candidate: counter steep coordinates directly
        diag = np.diag(H)
        if np.all(diag > self.EIG_FLOOR):
            candidates.append(1.0 / np.sqrt(diag))

        # Effective-eigenvalue candidates: counter eigenvector-weighted steepness
        eff = (V ** 2) @ eigs
        if np.all(eff > self.EIG_FLOOR):
            for power in self.EFF_POWERS:
                candidates.append(1.0 / (eff ** power))

        # Boost candidates: emphasize bottom eigen-directions to flatten valleys
        n_bottom = max(1, min(self.MAX_BOOST_EIGVECS, self.N // 4))
        boost = np.zeros(self.N, dtype=np.float64)
        for k in range(n_bottom):
            weight = min(float(eigs[-1] / max(eigs[k], self.EIG_FLOOR) - 1.0),
                         self.MAX_BOOST_WEIGHT)
            boost += weight * (V[:, k] ** 2)
        mean_boost = max(float(np.mean(boost)), self.PI_FLOOR)
        centered = boost / mean_boost - 1.0
        for alpha in self.BOOST_ALPHAS:
            candidates.append(1.0 + alpha * centered)
        return candidates

    def _select_best(self,
                     candidates: list[np.ndarray],
                     H: np.ndarray,
                     baseline_spread: float) -> tuple[np.ndarray, float]:
        """Project candidates and return the vector with minimum Hessian spread."""
        # Candidate selection: keep only vectors that improve Hessian conditioning
        identity = np.ones(self.N)
        best_pi = identity
        best_spread = baseline_spread
        for raw in candidates:
            pi = self._project(raw)
            spread = self._spread_of(pi, H)
            if spread < best_spread:
                best_spread = spread
                best_pi = pi
        return best_pi, best_spread

    def _refine_gradient_descent(self,
                                 pi: np.ndarray,
                                 H: np.ndarray,
                                 best_pi: np.ndarray,
                                 best_spread: float) -> tuple[np.ndarray, float]:
        """Refine precision by finite-difference descent until spread stops improving."""
        # Offline refinement: finite-difference descent on Hessian spread
        pi = pi.copy()
        lr = self.GD_LEARNING_RATE
        eps = self.GD_EPSILON
        for _ in range(self.GD_MAX_ITERS):
            current = self._spread_of(pi, H)
            grad = np.zeros(self.N, dtype=np.float64)
            for i in range(self.N):
                pi_plus = pi.copy()
                pi_plus[i] += eps
                grad[i] = (self._spread_of(pi_plus, H) - current) / eps
            pi_new = self._project(pi - lr * grad)
            new_spread = self._spread_of(pi_new, H)
            if new_spread < current:
                pi = pi_new
                if new_spread < best_spread:
                    best_spread = new_spread
                    best_pi = pi_new
            else:
                lr *= self.GD_LR_DECAY
                if lr < self.GD_LR_MIN:
                    break
        return best_pi, best_spread

    def _precompute_aniso_pi(self, idx: int) -> np.ndarray:
        """Compute a Hessian-aware precision vector for one stored pattern."""
        # Near-clean branch precomputation: find equilibrium and local Hessian
        a_star = self.model.find_equilibrium(self.X[idx])
        H = self.model.hessian(a_star)
        H = 0.5 * (H + H.T)

        # Stability fallback: reject non-positive local curvature
        eigs, V = np.linalg.eigh(H)
        if float(eigs[0]) <= self.EIG_FLOOR:
            return np.ones(self.N)

        identity = np.ones(self.N)
        identity_spread = self._spread_of(identity, H)

        # Optimize anisotropic precision against identity baseline
        candidates = self._generate_candidates(H, eigs, V)
        best_pi, best_spread = self._select_best(candidates, H, identity_spread)

        best_pi, best_spread = self._refine_gradient_descent(
            best_pi, H, best_pi, best_spread
        )

        if best_spread < identity_spread:
            return best_pi

        # Stability fallback: identity wins if anisotropy worsens conditioning
        return identity

    def _retrieval_precision(self, q: np.ndarray) -> np.ndarray:
        """Return inverse-gradient precision for corrupted retrieval queries."""
        # Corrupted-query branch: inverse-gradient precision attention
        g = self.model.gradient(q)
        return self._project(1.0 / (np.abs(g) + self.GRADIENT_REG))

    def predict_precision(self, corrupted_query: np.ndarray) -> np.ndarray:
        """Predict a positive precision vector for a corrupted query.

        The query is reshaped and normalized before scoring. If it is invalid,
        non-finite, or zero-norm, identity precision is returned. Queries whose
        cosine similarity to a stored normalized pattern exceeds
        NEAR_CLEAN_THRESHOLD use the cached anisotropic precision branch;
        otherwise the inverse-gradient retrieval branch is used. Returned cached
        vectors are copied to protect internal state.
        """
        # Online prediction: normalize incoming query and validate input
        q = np.asarray(corrupted_query, dtype=np.float64).reshape(self.N)
        n = np.linalg.norm(q)
        if not np.all(np.isfinite(q)) or n <= self.PI_FLOOR:
            return np.ones(self.N)
        q = q / n

        # Online routing: cosine similarity search against stored memories
        cosines = self.X @ q
        best_idx = int(np.argmax(cosines))
        best_cosine = float(cosines[best_idx])

        # Path A: near-clean anisotropy probe uses cached Hessian-aware precision
        if best_cosine > self.NEAR_CLEAN_THRESHOLD:
            return self._aniso_pi[best_idx].copy()

        # Path B: corrupted retrieval uses dynamic inverse-gradient precision
        return self._retrieval_precision(q)
