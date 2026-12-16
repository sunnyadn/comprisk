"""Regression cases for positive ridge, including predictions away from the fitted rows."""

import pickle
from decimal import FloatOperation, Inexact, localcontext
from itertools import permutations, product

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from comprisk import PenalizedFineGrayRegression as Pfg


def _mirror():
    u, v, w, z = np.array(list(product([-1.0, 1.0], repeat=4))).T
    e = np.where((u + v > 0) | ((u + v == 0) & (z == 1)), 1, 2)
    x = np.c_[u, v, u - v / 2 + w * 2**-14]
    labels = np.arange(32) % 2
    np.random.default_rng(38).shuffle(labels)
    y = np.empty((32, 3))
    d = np.empty(32, int)
    y[labels == 0] = x
    y[labels == 1] = x * [1, 1, -1]
    d[labels == 0] = d[labels == 1] = e
    return x, e, y, d


@pytest.mark.parametrize("cols", list(permutations(range(3))))
def test_joint_path_and_out_of_fold_predictions(cols):
    """Independent 125-digit solve of the three score equations, one tied risk set."""
    x, e, y, d = _mirror()
    grid = [1e-6, 1e-7, 1e-8]
    refs = np.array(
        [
            [0.4273380868873018, 0.6102879758403622, 0.12196691787917063],
            [0.42824024643267194, 0.6098388735623637, 0.12106578370399036],
            [0.43657080903631523, 0.6056737900106797, 0.11273532365585144],
        ]
    )
    kw = dict(penalty="ridge", standardize=False)
    m = Pfg(**kw, lambdas=grid).fit(x[:, cols], np.ones(16), e)
    assert m.selection_resolved_ and m.lambda_ == grid[-1]
    np.testing.assert_allclose(m.coef_path_.T, refs[:, cols], rtol=1e-13)
    for lam, ref in zip(grid, refs, strict=True):
        cold = Pfg(**kw, lambdas=[lam]).fit(x[:, cols], np.ones(16), e)
        np.testing.assert_allclose(cold.coef_, ref[list(cols)], rtol=1e-13)
    test = np.array([[0.0, 0.0, 10.0]])[:, cols]
    assert m.predict(test).item() == pytest.approx(1.1273532365585144, abs=1e-13)
    m = pickle.loads(pickle.dumps(m))
    assert m.predict_cumulative_incidence(test, [1.0]).item() == pytest.approx(
        0.6858242432400613, abs=1e-13
    )
    cv = Pfg(**kw, lambdas=grid, cv=2, cv_random_state=38).fit(y[:, cols], np.ones(32), d)
    np.testing.assert_allclose(
        cv.cv_deviance_, [125.66087906478238, 125.64670138923707, 125.52086123231173], rtol=1e-13
    )
    assert cv.lambda_min_ == cv.lambda_1se_ == grid[-1]


def test_near_tie_cv_rescores_contenders():
    _, _, x, e = _mirror()
    m = Pfg(
        penalty="ridge", lambdas=[0.1, 0.1 + 1e-13], standardize=False, cv=2, cv_random_state=38
    ).fit(x, np.ones(32), e)
    assert m.lambda_min_ == 0.1 and m.selection_resolved_


def test_ridge_separate_nonzero_count_and_selection():
    r, s = np.array(list(product([-1.0, 0.0, 1.0], repeat=2))).T
    for unit in [1, 3, 5, 10]:
        m = Pfg(penalty="ridge", lambdas=[0.001]).fit(
            np.c_[r, unit * s, r - s], np.ones(9), np.where(r + s >= 0, 1, 2)
        )
        assert m.coef_[2] == 0
        assert m.bic_path_[0] == pytest.approx(28.717384677595703, abs=1e-12)
    for q in (1e-40, 1e-80):
        x = [[-1, 1], [-1, -1], [1, 1], [1, -1], [0, q], [0, -q]]
        m = Pfg(penalty="ridge", lambdas=[0.125], standardize=False).fit(
            x, np.ones(6), [1, 2, 2, 1, 1, 2]
        )
        assert m.coef_[0] == 0
        assert m.coef_[1] / q == pytest.approx(4 / 11, abs=1e-14)
    # A vanishing marginal score is insufficient to decide the support.
    x = [[-2, 1], [1, 1], [1, 1], [3, -1], [-1, -1], [-2, -1]]
    with pytest.warns(ConvergenceWarning, match="selection is uncertain"):
        m = Pfg(penalty="ridge", lambdas=[0.1, 0.03], standardize=False).fit(
            x, np.ones(6), [1, 1, 1, 2, 2, 2]
        )
    assert m.converged_ and not m.selection_resolved_
    assert np.isnan(m.bic_path_).all()
    np.testing.assert_array_equal(m.lambda_candidates_, [0.1, 0.03])


def test_true_tie_and_bic_gap_below_double_spacing():
    u = np.repeat([-1.0, 1.0], 8)
    x = np.c_[u, 1e4 * u]
    e = [1, 2, 2, 2] * 2 + [1, 1, 1, 2] * 2
    opts = dict(penalty="ridge", standardize=False, lambdas=[1e-4, 1e-10])
    with localcontext() as dc:
        dc.prec = 8
        dc.traps[Inexact] = dc.traps[FloatOperation] = True
        m = Pfg(**opts).fit(x, np.ones(16), e)
        assert m.lambda_ == 1e-10 and m.selection_resolved_
        with pytest.warns(ConvergenceWarning, match="selection is uncertain"):
            tied = Pfg(**opts).fit(x, np.ones(16), [1, 2, 2, 1] * 4)
        assert tied.lambda_ == 1e-4 and not tied.selection_resolved_
        assert tied.converged_path_.all()
        np.testing.assert_array_equal(tied.lambda_candidates_, opts["lambdas"])


def test_ridge_stratum_end_and_recoded_cause():
    # The two subjects in A have no follow-up at the event in B.
    # Omitting the two would change n*lambda, so adjust lambda to compensate.
    x = np.array([[30.0, -8.0], [19.0, 12.0], [-1.0, 1.0], [1.0, 2.0], [2.0, 3.0], [0.0, -2.0]])
    t = np.arange(6.0)
    e = np.array([2, 2, 1, 2, 1, 0])
    opts = dict(penalty="ridge", standardize=False)
    ref = Pfg(**opts, lambdas=[0.15, 1.5e-11]).fit(x[2:], t[2:], e[2:])
    fit = Pfg(**opts, cause=4, cencode=-1, lambdas=[0.1, 1e-11]).fit(
        x, t, [2, 2, 4, 2, 4, -1], cengroup=["A"] * 2 + ["B"] * 4
    )
    np.testing.assert_allclose(fit.coef_path_, ref.coef_path_, atol=1e-12)
    np.testing.assert_allclose(fit.se_path_, ref.se_path_, atol=1e-12)
    np.testing.assert_allclose(fit.deviance_path_, ref.deviance_path_, atol=1e-12)


def test_ridge_constant_in_training_fold():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 2))
    t = rng.exponential(size=40) + 0.1
    e = rng.choice(3, 40, p=[0.2, 0.5, 0.3])
    m = Pfg(penalty="ridge", cv=5, cv_random_state=3, lambdas=[0.1, 0.01]).fit(
        np.c_[x, np.eye(40)[5]], t, e
    )
    assert m.cv_n_valid_folds_ == 5 and m.lambda_min_ == 0.1
    np.testing.assert_allclose(m.cv_deviance_, [171.13869461, 172.235879], atol=1e-8, rtol=0)


def test_joint_iteration_limit():
    x, e, _, _ = _mirror()
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        m = Pfg(penalty="ridge", lambdas=[1e-8], max_iter=1).fit(x, np.ones(16), e)
    assert m.n_iter_ == 1 and not m.converged_ and not m.selection_resolved_
    assert not m.lambda_candidates_.size and np.isnan(m.se_).all()


@pytest.mark.parametrize("width", [13, 64])
def test_wide_weak_contrast_preserved(width):
    x, e, _, _ = _mirror()
    design = np.pad(x, ((0, 0), (0, width - 3)))
    fit = Pfg(penalty="ridge", standardize=False, lambdas=[1e-8]).fit(design, np.ones(len(e)), e)
    assert fit.converged_
    assert fit.coef_[2] == pytest.approx(0.11273532365585144, abs=1e-13)
    np.testing.assert_array_equal(fit.coef_[3:], 0.0)
    np.testing.assert_array_equal(fit.se_[3:], 0.0)


def test_all_constant_cv_has_no_unique_choice():
    with pytest.warns(ConvergenceWarning, match=r"lambda=1\.0 for prediction.*lambda_candidates_"):
        model = Pfg(penalty="ridge", lambdas=[1.0, 0.01], cv=2, cv_random_state=38).fit(
            np.ones((16, 2)), np.ones(16), np.ones(16, int)
        )
    assert model.converged_ and not model.selection_resolved_
    assert model.lambda_ == 1.0
    assert model.lambda_min_ is None and model.lambda_1se_ is None
    np.testing.assert_array_equal(model.lambda_candidates_, [1.0, 0.01])
    np.testing.assert_array_equal(model.coef_path_, 0.0)
    np.testing.assert_allclose(model.cv_deviance_, 2 * 16 * np.log(32))


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_selection_independent_of_candidate_order(order):
    from comprisk.penalized_fine_gray import _select

    # The two strongest penalties tie. The smallest one did not converge.
    grid = np.array([0.4, 0.1, 0.0])[list(order)]
    scores = np.where(grid > 0, 2.0, 0.0)
    ok = grid > 0
    for insertion in (range(3), reversed(range(3))):
        intervals = {i: (scores[i] - 0.1, scores[i] + 0.1) for i in insertion}
        winner, remaining, resolved = _select(grid, scores, ok, intervals)
        assert grid[winner] == 0.4 and not resolved
        assert set(grid[remaining]) == {0.4, 0.1}

    # Plain point-score ties use the largest penalty without an uncertainty warning.
    winner, remaining, resolved = _select(grid, scores, ok, {})
    assert grid[winner] == 0.4 and resolved and remaining == [winner]

    # A zero penalty has a score but no positive-ridge interval.
    positive = {i: (1.9, 2.1) for i in np.flatnonzero(ok)}
    winner, remaining, resolved = _select(grid, scores, np.ones(3, bool), positive)
    assert grid[winner] == 0.0 and resolved and remaining == [winner]


def test_unavailable_point_estimate_can_have_a_valid_interval():
    from comprisk.penalized_fine_gray import _select

    grid = np.array([0.0, 0.1])
    scores = np.array([3.0, np.nan])
    ok = np.ones(2, bool)
    assert _select(grid, scores, ok, {1: (1.0, 2.0)}) == (1, [1], False)
    assert _select(grid, scores, ~ok, {1: (1.0, 2.0)}) == (None, [], False)


def test_wide_ridge_standard_errors_are_optional():
    """A fit that only requests coefficients must solve the same system."""
    rng = np.random.default_rng(10)
    x = rng.normal(size=(48, 16))
    t = rng.exponential(size=len(x))
    e = rng.choice(3, len(x), p=[0.2, 0.5, 0.3])
    model = Pfg(penalty="ridge", lambdas=[1.0, 0.1], standardize=False)
    complete = model._path(x, t, e, None)
    scores = model._path(x, t, e, None, compute_se=False)
    assert len(scores["ridge"]) == 2
    for i, point in scores["ridge"].items():
        ref = complete["ridge"][i]
        assert point.se is None
        assert np.isfinite(ref.se).all()
        np.testing.assert_array_equal(point.coef, ref.coef)
        assert (point.dev, point.bic) == (ref.dev, ref.bic)


def test_precision_for_scoring_depends_on_the_score(monkeypatch):
    """An accurate training fit does not force a high-precision validation score."""
    from comprisk import _joint_ridge as jr

    x, e, full_x, full_e = _mirror()
    model = Pfg(penalty="ridge", lambdas=[0.1], standardize=False)
    fit = model._path(x, np.ones(len(x)), e, None, refine=(0,), compute_se=False)["ridge"][0]
    assert fit.precision and fit.se is None
    _, ctx = model._prepare(full_x, np.ones(len(full_x)), full_e, None)
    full = jr.Ridge(full_x, ctx, False, np.ones(3), model.tol, model.max_iter, np.zeros(3, int))
    score = 2 * full._loss(fit.coef)
    exact = jr.cv_interval(full, fit, score, fit.coef, refine=True)

    def unexpected(_):
        pytest.fail("well-resolved score should not require decimal evaluation")

    monkeypatch.setattr(full, "validation_deviance", unexpected)
    lo, hi = jr.cv_interval(full, fit, score, fit.coef)
    assert lo <= exact[0] <= exact[1] <= hi
    # Force a visible conversion error in the vector used for validation.
    changed = fit.coef.copy()
    changed[0] += 1e-10
    lo2, hi2 = jr.cv_interval(full, fit, 2 * full._loss(changed), changed)
    assert lo2 <= exact[0] <= exact[1] <= hi2
    assert hi2 - lo2 > hi - lo


def test_ridge_wide_duplicate_columns_match_the_small_problem():
    # Replacing each column by 16 copies at 1/4 scale preserves the
    # minimum penalty at any given prediction.
    _, _, x, e = _mirror()
    wide = np.repeat(x, 16, axis=1) / 4
    with pytest.warns(UserWarning, match="standard errors are NaN"):
        result = Pfg(
            penalty="ridge",
            lambdas=[1.0, 1e-6, 1e-7, 1e-8],
            standardize=False,
            cv=2,
            cv_random_state=38,
        ).fit(wide, np.ones(len(e)), e)
    assert result.lambda_min_ == 1e-8
    assert np.isnan(result.se_).all()
    np.testing.assert_allclose(
        result.cv_deviance_[1:],
        [125.66087906478238, 125.64670138923707, 125.52086123231173],
        rtol=1e-13,
    )


@pytest.mark.parametrize("n", [32, 4097])
def test_regularized_step_and_influence_match_svd(n):
    """Check both the Newton step and the influence on a rank-deficient design."""
    from comprisk import _joint_ridge as jr

    rng = np.random.default_rng(23)
    root = rng.normal(size=(n, 16))
    root[:, -1] = root[:, 0]
    g = rng.normal(size=16)
    ridge = n / 4
    step, chol = jr._newton_step(root, ridge, g)
    assert chol is not None
    _, s, v = np.linalg.svd(root, full_matrices=False)
    inv = (v.T / (s**2 + ridge)) @ v
    np.testing.assert_allclose(step, inv @ g, atol=1e-13)
    x, ctx = Pfg(penalty="ridge")._prepare(root, np.ones(n), np.ones(n, int), None)
    solver = jr.Ridge(x, ctx, False, np.ones(16), 1e-8, 100, np.zeros(16, int))
    sd = solver._factor_sd(root, ridge / len(x), np.zeros(16), chol)
    np.testing.assert_allclose(sd, np.linalg.norm(root @ inv, axis=0), rtol=1e-12)
    # An ill-conditioned problem still uses the augmented QR factor.
    _, chol = jr._newton_step(root, 1e-8, g)
    assert chol is None


@pytest.mark.parametrize("stratified", [False, True])
def test_grouped_ridge_score_matches_explicit_risk_sets(stratified):
    """Include censorings at 0, ties, and a stratum that leaves follow-up early."""
    from comprisk import _joint_ridge as jr

    rng = np.random.default_rng(94)
    n = 617
    x = rng.normal(size=(n, 3))
    group = np.arange(n) % 4 if stratified else np.zeros(n, dtype=int)
    time = rng.integers(0, 11 + group * 3, size=n)
    event = rng.integers(0, 3, size=n)
    event[group == 1] = 0
    event[group == 2] = 2
    _, ctx = Pfg(penalty="ridge")._prepare(x, time, event, group)
    risk = np.exp(x[:, 0].astype(np.longdouble))
    expected = -ctx.is_cause.astype(np.longdouble)
    for cases, idx, weights in jr._active_weights(ctx):
        v = risk[idx] * np.array([float(w) for w in weights])
        expected[idx] += len(cases) * v / v.sum()
    actual, _ = jr._grouped_score(ctx, risk)
    np.testing.assert_allclose(actual, expected, rtol=5e-14, atol=5e-15)


def test_ridge_many_ties_rechecks_a_small_effect_without_decimal(monkeypatch):
    """An ordinary large fit with a small slope must not expand all risk sets."""
    from comprisk import _joint_ridge as jr

    def unexpected(*args, **kwargs):
        pytest.fail("unnecessary decimal solve")

    monkeypatch.setattr(jr.Ridge, "precise", unexpected)
    monkeypatch.setattr(jr.Ridge, "mixed", unexpected)
    event = np.tile([1, 1, 2, 0], 1024)
    x = np.tile([1.0, -1.0, 1.0, -1.0], 1024)
    x[event == 1] += 2e-6
    model = Pfg(penalty="ridge", lambdas=[1.0], n_jobs=1)
    model.fit(np.c_[x, np.ones(len(x))], np.ones(len(x)), event)
    assert model.converged_
    # At zero the score per row is 5e-7, the penalized curvature is 1.5.
    np.testing.assert_allclose(model.coef_, [5e-7 / 1.5, 0.0], rtol=1e-7)


def test_residual_ignores_nonmembers_after_scaling():
    from comprisk import _joint_ridge as jr

    t = np.r_[0.0, np.ones(14)]
    event = np.r_[np.zeros(12, int), 1, 1, 1]
    residuals = []
    for far in (0.0, -(2.0**57)):
        data = np.zeros((15, 2))
        data[0] = far
        data[-1] = [1, 2]
        x, ctx = Pfg(penalty="ridge")._prepare(data, t, event, None)
        solver = jr.Ridge(x, ctx, False, np.ones(2), 1e-8, 100, np.zeros(2, int))
        residuals.append(solver._extended_residual(np.array([0.1, 0.2]), 0.01))
    assert np.isfinite(residuals[0])
    assert residuals[0] == residuals[1]
