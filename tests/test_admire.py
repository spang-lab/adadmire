import numpy
import pytest

import adadmire
import adadmire.main


class _Stop(Exception):
    pass


def test_admire_forwards_fitting_options_to_loo_cv_cor(monkeypatch):
    """admire() must pass oIterations, oTol and t on to loo_cv_cor()."""
    captured = {}

    def fake_loo_cv_cor(X, D, levels, lambda_seq, **kwargs):
        captured.update(kwargs)
        raise _Stop  # skip the (slow) remaining computation

    monkeypatch.setattr(adadmire.main, "loo_cv_cor", fake_loo_cv_cor)
    X = numpy.zeros((3, 2))
    D = numpy.zeros((3, 2))
    levels = numpy.array([2])
    with pytest.raises(_Stop):
        adadmire.admire(X, D, levels, numpy.array([0.1]), oIterations=7, oTol=1e-3, t=0.2)
    assert captured == {"oIterations": 7, "oTol": 1e-3, "t": 0.2}


def test_version_is_exported():
    assert isinstance(adadmire.__version__, str)


def _toy(n=30, seed=0):
    """Six continuous features and two discrete ones (2 and 3 states) that shift them."""
    rng = numpy.random.default_rng(seed)
    a, b = rng.integers(0, 2, n), rng.integers(0, 3, n)
    Z = rng.normal(size=(n, 4))
    X = numpy.column_stack([Z[:, 0] + 2 * a, Z[:, 0] + Z[:, 1], Z[:, 2] + 2 * (b == 1) - (b == 2),
                            Z[:, 2] + Z[:, 3], Z[:, 3] + a, Z[:, 1]])
    X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    D = numpy.zeros((n, 5))
    D[numpy.arange(n), a] = 1
    D[numpy.arange(n), 2 + b] = 1
    return X, D, numpy.array([2, 3])


def test_admire_corrects_an_anomaly_in_the_first_discrete_variable(monkeypatch):
    """Up to v1.0.16 this raised 'ValueError: max() iterable argument is empty'."""
    X, D, levels = _toy()
    D_hat = numpy.where(D == 1, 0.9, 0.05)
    D_hat[:, :2] = numpy.where(D[:, :2] == 1, 0.9, 0.1)
    wrong = int(numpy.where(D[0, :2] == 1)[0][0])
    D_hat[0, :2] = 0.999
    D_hat[0, wrong] = 0.001  # sample 0: the recorded state of variable 1 is very unlikely
    monkeypatch.setattr(adadmire.main, "loo_cv_cor",
                        lambda X, D, levels, lam, **kw: (None, numpy.ones(X.shape), lam, X.copy(), D_hat))
    monkeypatch.setattr(adadmire.main, "get_threshold_continuous",
                        lambda X, X_hat, dev: (X, 0., 0, numpy.zeros((0, 2), dtype=int)))
    X_cor, n_cont, pos_cont, D_cor, n_disc, pos_disc = adadmire.admire(X, D, levels, numpy.array([0.3]))
    assert n_disc == 1 and pos_disc.tolist() == [[0], [wrong]]
    assert D_cor[0, :2].tolist() == (1 - D[0, :2]).tolist()
    numpy.testing.assert_array_equal(D_cor[1:], D[1:])
    numpy.testing.assert_array_equal(D_cor[0, 2:], D[0, 2:])


@pytest.mark.parametrize("lam", [[0.3], [0.6, 0.3, 0.15]])
def test_impute_fills_missing_values(lam):
    """Up to v1.0.16 a single penalty imputed zeros for every missing value."""
    X, D, levels = _toy()
    X_na, D_na = X.copy(), D.copy()
    X_na[3, 2] = X_na[7, 0] = numpy.nan
    D_na[5, 2:] = numpy.nan
    X_imp, D_imp, lam_opt = adadmire.impute(X_na, D_na, levels, numpy.array(lam))
    assert not numpy.isnan(X_imp).any() and not numpy.isnan(D_imp).any()
    observed = ~numpy.isnan(X_na)
    numpy.testing.assert_array_equal(X_imp[observed], X[observed])
    assert D_imp[5, 2:].sum() == 1
    assert abs(X_imp[3, 2]) > 1e-12 and abs(X_imp[7, 0]) > 1e-12
    assert lam_opt[0] in lam
