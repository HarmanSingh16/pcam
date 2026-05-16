from __future__ import annotations

import numpy as np

from adapters.myteam import Engine


def _params(n: int) -> dict[str, object]:
    return {
        "R": np.eye(n),
        "eta": 0.1,
        "beta": 2.0,
        "dt": 0.02,
        "T_max": 50,
        "tol": 1e-7,
        "T_in": 5,
        "pi_min": 0.1,
        "pi_max": 10.0,
    }


def _patterns() -> np.ndarray:
    return np.array([
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0],
    ])


def _engine() -> Engine:
    return Engine(_patterns(), _params(4))


def test_patterns_are_unit_normalized_after_construction() -> None:
    engine = _engine()
    assert np.allclose(np.linalg.norm(engine.X, axis=1), 1.0)


def test_precompute_aniso_pi_returns_valid_projected_vector() -> None:
    engine = _engine()
    pi = engine._precompute_aniso_pi(0)
    assert pi.shape == (engine.N,)
    assert np.all(pi > 0.0)
    assert np.all(pi >= engine.pi_min - 1e-9)
    assert np.all(pi <= engine.pi_max + 1e-9)


def test_spread_of_consistent_for_presymmetrized_hessian() -> None:
    engine = _engine()
    H_raw = np.array([
        [3.0, 0.2, 0.0, 0.0],
        [0.2000000001, 2.0, 0.1, 0.0],
        [0.0, 0.0999999999, 1.5, 0.2],
        [0.0, 0.0, 0.2, 1.0],
    ])
    H_sym = 0.5 * (H_raw + H_raw.T)
    pi = np.array([1.2, 0.8, 1.1, 0.9])
    assert np.isclose(engine._spread_of(pi, H_sym), engine._spread_of(pi, H_sym.copy()))


def test_predict_precision_branches_on_cosine_threshold() -> None:
    engine = _engine()
    near = engine.X[0] * 2.0
    far = np.array([-1.0, -1.0, -1.0, -1.0])
    assert np.allclose(engine.predict_precision(near), engine._aniso_pi[0])
    assert np.allclose(engine.predict_precision(far), engine._retrieval_precision(far / np.linalg.norm(far)))


def test_class_constants_defaults() -> None:
    assert Engine.NEAR_CLEAN_THRESHOLD == 0.85
    assert Engine.GRADIENT_REG == 0.01
    assert Engine.EIG_FLOOR == 1e-9
    assert Engine.PI_FLOOR == 1e-12
    assert Engine.GD_LEARNING_RATE == 0.05
    assert Engine.GD_EPSILON == 1e-4
    assert Engine.GD_MAX_ITERS == 40
    assert Engine.GD_LR_DECAY == 0.7
    assert Engine.GD_LR_MIN == 1e-4
    assert Engine.MAX_BOOST_EIGVECS == 8
    assert Engine.MAX_BOOST_WEIGHT == 10.0
    assert Engine.BOOST_ALPHAS == (0.3, 0.5, 1.0, 2.0, 3.0, 5.0)
    assert Engine.EFF_POWERS == (0.5, 1.0, 1.5)


def test_generate_candidates_non_empty_for_well_conditioned_hessian() -> None:
    engine = _engine()
    H = np.diag([1.0, 2.0, 3.0, 4.0])
    eigs, V = np.linalg.eigh(H)
    candidates = engine._generate_candidates(H, eigs, V)
    assert len(candidates) > 0


def test_select_best_does_not_exceed_baseline() -> None:
    engine = _engine()
    H = np.diag([1.0, 2.0, 3.0, 4.0])
    baseline = engine._spread_of(np.ones(engine.N), H)
    candidates = [np.array([4.0, 2.0, 4.0 / 3.0, 1.0])]
    pi, spread = engine._select_best(candidates, H, baseline)
    assert pi.shape == (engine.N,)
    assert spread <= baseline


def test_refine_gradient_descent_does_not_increase_spread() -> None:
    engine = _engine()
    H = np.diag([1.0, 2.0, 3.0, 4.0])
    pi = np.ones(engine.N)
    baseline = engine._spread_of(pi, H)
    refined, spread = engine._refine_gradient_descent(pi, H, pi, baseline)
    assert refined.shape == (engine.N,)
    assert spread <= baseline


def test_precompute_regression_is_deterministic_for_fixed_patterns() -> None:
    engine_a = _engine()
    engine_b = _engine()
    for idx in range(engine_a.K):
        assert np.allclose(engine_a._aniso_pi[idx], engine_b._aniso_pi[idx])


def test_integration_valid_queries_and_spread_goal() -> None:
    engine = _engine()
    near = engine.X[0] * 1.01
    far = np.array([-1.0, -1.0, -1.0, -1.0])
    zero = np.zeros(engine.N)
    bad = np.array([np.nan, 1.0, 2.0, np.inf])

    for q in (near, far, zero, bad):
        pi = engine.predict_precision(q)
        assert pi.shape == (engine.N,)
        assert np.all(np.isfinite(pi))
        assert np.all(pi > 0.0)

    assert np.allclose(engine.predict_precision(zero), np.ones(engine.N))
    assert np.allclose(engine.predict_precision(bad), np.ones(engine.N))

    for idx, pi in engine._aniso_pi.items():
        H = engine.model.hessian(engine.model.find_equilibrium(engine.X[idx]))
        H = 0.5 * (H + H.T)
        assert engine._spread_of(pi, H) <= engine._spread_of(np.ones(engine.N), H)
