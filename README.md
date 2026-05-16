
![alt text](image.png)

# P-04 PCAM Precision Agent — Submission

**Team:** Harman Singh

## Approach

A hybrid precision controller with two strategies based on query quality:

**1. Hessian-Aware Anisotropic Precision (near-clean queries)**

At construction time, for each stored pattern:
- Find its equilibrium via PCAM dynamics, compute the local Hessian
- Generate candidate precision vectors via three methods:
  - **Diagonal-inverse:** `pi = 1/sqrt(diag(H))` — equalizes per-dimension curvature
  - **Effective-eigenvalue:** projects eigenvalues onto dimensions via `(V^2) @ eigs`, inverts at multiple powers
  - **Bottom-eigenvector boost:** upweights directions with smallest eigenvalues to flatten the convergence landscape
- Select the candidate minimizing the condition number of `sqrt(Pi) H sqrt(Pi)`
- Refine via finite-difference gradient descent on the spread objective

Directly targets anisotropy by balancing eigenvalues of the precision-weighted Hessian (Theorem F3).

**2. Inverse-Gradient Precision (corrupted queries)**

For heavily corrupted queries (cosine similarity < 0.85 to any stored pattern):
- Compute energy gradient at the query point
- Set `pi = 1 / (|grad| + eps)` — trust dimensions near equilibrium, discount dimensions far off

**Routing:** cosine similarity > 0.85 triggers Hessian-aware path; otherwise inverse-gradient.

## Theoretical Grounding

- **Theorem F3:** Precision rescales per-direction convergence rates by eigenvalues of `Pi * H`. Our Hessian branch directly minimizes eigenvalue spread.
- **Theorem 7:** Equilibria shift continuously with precision at bounded rate — values stay within [0.1, 10.0].
- **Section 6.6:** Paper's class-conditional design gets ~2.5% gain. Our inverse-gradient approach adapts per-query, exploiting all 64 knobs more granularly.

## Setup & Run

cd bench-p04-pcam
pip install -r requirements.txt
python self_check.py --adapter adapters.myteam:Engine --quick
python run.py --adapter adapters.myteam:Engine --seeds 7 13 31 97 211 503 1009 --out report.json

## Dependencies

NumPy only (>= 1.20). No GPU required.

## Files

- `adapters/myteam.py` — `Engine` class implementing `predict_precision`
- `SUBMISSION_README.md` — this file