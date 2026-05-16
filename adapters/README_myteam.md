# MyTeam PCAM Precision Agent

## Approach

This adapter implements a hybrid dual-regime precision agent. For noisy retrieval queries, it trains a small NumPy-only MLP during adapter construction to blend a fixed library of precision candidates. For near-clean anisotropy probes, it switches to precomputed Hessian-optimized precision vectors for the nearest stored pattern.

The adapter reconstructs a local `PCAMModel` from the supplied `stored_patterns` and `model_params`. During initialization it finds one equilibrium per stored pattern, computes the local Hessian, and searches structured diagonal precision candidates that reduce the symmetrized Hessian spread.

The retrieval controller is calibrated per seed using synthetic corrupted probes generated from the stored patterns. Each candidate precision is scored with short PCAM dynamics, the candidate scores are converted to soft labels, and a one-hidden-layer `tanh` MLP learns softmax candidate weights. A validation split compares the MLP blend against the deterministic linear selector and the best single candidate; the adapter enables the MLP only when it is at least as robust as the fallback for that seed.

## Setup

No additional dependencies are required beyond NumPy and the project's existing PCAM modules.

Run the quick check with:

```powershell
python -X utf8 self_check.py --adapter adapters.myteam:Engine --quick
```

## Design Rationale

For retrieval, the corrupted query is injected during the input window. The candidate library includes inverse-gradient, class-magnitude, query-magnitude, and identity precision families. The MLP does not directly emit an `N`-dimensional precision vector; it emits candidate weights from scalar query features, keeping the policy dimension-independent and reducing overfit risk on the small in-seed calibration set.

For anisotropy, the agent uses the paper's Theorem F3 perspective: diagonal precision rescales per-direction convergence rates through `Pi^(1/2) H Pi^(1/2)`. The optimizer searches simple eigenvector-derived precision families that suppress the dominant Hessian direction, boost the weakest direction, or combine both when needed.

This also connects to Section 6.6's class-conditional idea: the adapter selects or blends precision based on nearest-pattern and soft class statistics when the query is noisy, while using pattern-specific Hessian precision when the query is near clean.

## Limitations

The anisotropy reduction is bounded by the structure of the Hessian. In this benchmark the dominant eigenvector is often close to uniform, which limits how much a diagonal precision vector can reshape the eigenspectrum. In practice, this makes reductions around `1.1x` to `1.2x` close to the expected ceiling for this diagonal-only setting.

The retrieval strategy is intentionally conservative. The MLP is trained on small synthetic probe sets, so validation gating falls back to the deterministic selector when the learned blend does not match fallback accuracy. The cosine threshold is used to avoid applying near-clean Hessian precision to noisy retrieval queries.
