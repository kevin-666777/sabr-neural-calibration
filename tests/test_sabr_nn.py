"""Unit tests for the analytical and data components. Run with: pytest -q"""
import numpy as np
import pytest

from sabr_nn.sabr import hagan_vol_np, alpha_from_atm_vol, sabr_mc_smile, density_np
from sabr_nn.data import DataConfig, generate_dataset, prepare_splits, ParamTransform
from sabr_nn.calibrate_lm import calibrate_batch

F, T, BETA, RHO, NU = 0.04, 1.0, 0.5, -0.3, 0.5


@pytest.fixture(scope="module")
def alpha():
    return alpha_from_atm_vol(0.30, F, T, BETA, RHO, NU)


def test_atm_vol_matches_target(alpha):
    assert hagan_vol_np(F, F, T, alpha, BETA, RHO, NU) == pytest.approx(0.30, abs=1e-10)


def test_continuity_through_atm(alpha):
    """The Taylor branch at |z| < eps must join the exact branch smoothly."""
    # Fine grid straddling the switch point (|z| = 1e-4 corresponds to |K/F - 1| of order 1e-4 here).
    K = F * (1 + np.linspace(-5e-4, 5e-4, 201))
    v = hagan_vol_np(K, F, T, alpha, BETA, RHO, NU)
    assert np.all(np.isfinite(v))
    # A jump at the switch would show up as a spike in the second difference.
    assert np.max(np.abs(np.diff(v, 2))) < 1e-10


def test_beta_one_zero_volvol_is_flat():
    """With beta = 1 and nu -> 0 the model is Black with vol alpha."""
    K = F * np.linspace(0.7, 1.3, 7)
    v = hagan_vol_np(K, F, T, 0.25, 1.0, 0.0, 1e-8)
    assert np.allclose(v, 0.25, atol=1e-8)


def test_stable_in_deep_wings():
    K = F * np.array([0.05, 0.2, 5.0])
    with np.errstate(all="raise"):
        v = hagan_vol_np(K, F, 5.0, 0.06, BETA, 0.9, 1.5)
    assert np.all(np.isfinite(v))


def test_hagan_close_to_monte_carlo(alpha):
    m = np.array([0.85, 1.0, 1.15])
    iv_mc = sabr_mc_smile(F, T, alpha, BETA, RHO, NU, m, n_paths=100_000, n_steps=200, seed=1)
    iv_h = hagan_vol_np(F * m, F, T, alpha, BETA, RHO, NU)
    assert np.max(np.abs(iv_mc - iv_h)) < 0.005  # 50 vol bp; MC noise + discretisation


def test_density_integrates_to_about_one(alpha):
    K, d = density_np(np.array([F]), np.array([T]), np.array([alpha]), BETA, np.array([RHO]), np.array([NU]),
                      m_lo=0.01, m_hi=6.0, n=4000)
    mass = np.sum(d[0]) * (K[0, 1] - K[0, 0])
    assert 0.9 < mass < 1.05  # part of the mass sits at / near zero (absorbing boundary)


def test_param_transform_roundtrip():
    ds, _ = generate_dataset(2000, DataConfig(), seed=0)
    tf = ParamTransform().fit(ds["params"])
    back = tf.from_y(tf.to_y(ds["params"]))
    assert np.allclose(back, ds["params"], rtol=1e-9, atol=1e-12)


def test_dataset_and_splits():
    ds, stats = generate_dataset(5000, DataConfig(), seed=0)
    assert stats["kept"] >= 5000
    splits, xs, yt = prepare_splits(ds, seed=0)
    n = sum(len(splits[k]["x"]) for k in ("train", "val", "test"))
    assert n == 5000
    assert np.allclose(splits["train"]["x"].mean(0), 0, atol=1e-5)
    assert not set(splits["train"]["idx"]) & set(splits["test"]["idx"])


def test_lm_recovers_parameters_on_clean_data():
    ds, _ = generate_dataset(50, DataConfig(), seed=3)
    res = calibrate_batch(ds["K"], ds["iv_clean"], ds["F"], ds["T"], 0.5)
    assert res["success"].all()
    assert np.max(np.abs(res["params"] - ds["params"])) < 1e-5


def test_static_arbitrage_checks():
    from sabr_nn.evaluate import static_arbitrage_rates, butterfly_violation_rate

    Fv, Tv = np.array([0.04, 0.04]), np.array([1.0, 3.0])
    # a mild smile is clean; a long-dated, high vol-of-vol, strongly skewed one breaks the Hagan formula
    params = np.array([[0.05, -0.2, 0.3], [0.08, -0.75, 0.8]])
    r_ok = static_arbitrage_rates(params[:1], Fv[:1], Tv[:1], 0.5)
    assert r_ok["any_static_%"] == 0.0
    r_bad = static_arbitrage_rates(params[1:], Fv[1:], Tv[1:], 0.5)
    assert r_bad["butterfly_%"] == 100.0
    assert butterfly_violation_rate(params, Fv, Tv, 0.5) == 0.5


def test_calendar_condition():
    from sabr_nn.data import DataConfig, generate_pair_dataset
    from sabr_nn.evaluate import calendar_violation_rate

    cfg = DataConfig()
    pr = generate_pair_dataset(2000, cfg, seed=3)
    assert (pr["T2"] > pr["T1"]).all() and pr["T2"].max() <= cfg.T_range[1]
    args = (pr["T1"], pr["T2"], pr["F"], cfg.beta, cfg.moneyness)
    # same parameters at a longer maturity: total variance increases
    assert calendar_violation_rate(pr["params"], pr["params"], *args) == 0.0
    # halving alpha at the longer maturity lowers total variance: every pair must be flagged
    low = pr["params"] * np.array([0.5, 1.0, 1.0])
    assert calendar_violation_rate(pr["params"], low, *args) == 100.0
