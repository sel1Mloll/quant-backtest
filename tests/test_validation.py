"""防过拟合验证工具单测：DSR / 参数高原 / CSCV-PBO / Purged Walk-Forward / 因果审计 / PIT 护栏"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from backtest.engine import BacktestEngine
from backtest.strategies import BaseStrategy, MovingAverageCross
from backtest.cost_model import CostModel
from backtest.validation import (
    deflated_sharpe_ratio, score_parameter_plateau, scan_parameter_plateau,
    cscv_pbo, purged_walk_forward, causality_audit,
)
from backtest.pit_guard import (
    OutOfRangeError, check_dataframe_ceiling, require_on_or_before, file_fingerprint,
)


def make_data(n=260, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    rets = rng.normal(0.0005, 0.012, n)
    close = 10 * np.cumprod(1 + rets)
    open_ = close * (1 + rng.normal(0, 0.002, n))
    return pd.DataFrame({
        "date": dates, "open": open_,
        "high": np.maximum(open_, close) * 1.01,
        "low": np.minimum(open_, close) * 0.99,
        "close": close, "volume": rng.integers(1e5, 5e5, n).astype(float),
    })


class CheatingStrategy(BaseStrategy):
    """故意使用未来一日的策略，用于验证因果审计能抓出来"""
    def __init__(self):
        super().__init__("Cheat")

    def generate_signals(self, data):
        future = data["close"].shift(-1)
        s = (future > data["close"]).astype(int).fillna(0)
        return s.astype(int)


class TestDeflatedSharpe:
    def test_basic_properties(self):
        res = deflated_sharpe_ratio(1.5, n_obs=250, n_trials=10, periods_per_year=243)
        assert 0.0 <= res["dsr_prob"] <= 1.0
        assert res["observed_sharpe"] == 1.5
        assert res["n_obs"] == 250
        assert res["verdict"] in ("SIGNIFICANT_95", "MODERATE_80", "MARGINAL_60", "UNRELIABLE_OVERFIT")

    def test_more_trials_lower_prob(self):
        r1 = deflated_sharpe_ratio(1.2, n_obs=400, n_trials=2)
        r2 = deflated_sharpe_ratio(1.2, n_obs=400, n_trials=50)
        assert r1["dsr_prob"] > r2["dsr_prob"]
        assert r2["expected_max_null_sharpe"] > r1["expected_max_null_sharpe"]

    def test_more_obs_higher_confidence(self):
        r1 = deflated_sharpe_ratio(1.0, n_obs=100, n_trials=5)
        r2 = deflated_sharpe_ratio(1.0, n_obs=1000, n_trials=5)
        assert r2["dsr_prob"] > r1["dsr_prob"]

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            deflated_sharpe_ratio(float("nan"), n_obs=100)
        with pytest.raises(ValueError):
            deflated_sharpe_ratio(1.0, n_obs=1)
        with pytest.raises(ValueError):
            deflated_sharpe_ratio(1.0, n_obs=100, trials_sharpe_std=0)
        with pytest.raises(ValueError):
            deflated_sharpe_ratio(1.0, n_obs=100, kurtosis=0.5)

    def test_negative_sharpe_unreliable(self):
        res = deflated_sharpe_ratio(-0.5, n_obs=250, n_trials=10)
        assert res["verdict"] == "UNRELIABLE_OVERFIT"
        assert res["dsr_prob"] < 0.5


class TestPlateau:
    def test_flat_plateau_robust(self):
        res = score_parameter_plateau([1.0, 1.1, 1.05, 0.95, 1.0], center_index=2)
        assert res["status"] == "ROBUST_PLATEAU"
        assert res["plateau_score"] >= 80

    def test_cliff_fragile(self):
        res = score_parameter_plateau([-0.5, -0.2, 1.2, -0.1, 0.1], center_index=2)
        assert res["status"] == "FRAGILE_CLIFF"
        assert res["plateau_score"] < 60

    def test_nonpositive_center_zero(self):
        res = score_parameter_plateau([-0.5, -0.2, -0.1, 0.0, 0.1], center_index=2)
        assert res["plateau_score"] == 0.0

    def test_scan_parameter_plateau_shape(self):
        df = make_data()
        kw = dict(cost_model=CostModel(), a_share_rules=True, code="600519")
        out = scan_parameter_plateau(
            df, lambda short_window, long_window: MovingAverageCross(short_window, long_window),
            {"short_window": [3, 5], "long_window": [10, 20]}, engine_kwargs=kw,
        )
        assert len(out["records"]) == 4
        assert out["best"] is not None
        assert "plateau" in out and "plateau_score" in out["plateau"]
        assert out["n_valid"] >= 1


class TestCSCV:
    def test_insufficient_strategies(self):
        r = cscv_pbo(np.random.randn(200, 1))
        assert r["ok"] is False

    def test_too_short(self):
        r = cscv_pbo(np.random.randn(10, 3))
        assert r["ok"] is False

    def test_one_clear_winner_has_low_pbo(self):
        rng = np.random.default_rng(1)
        t = 800
        winner = rng.normal(0.004, 0.01, t)
        noise = rng.normal(0.0, 0.01, (t, 5))
        mat = np.column_stack([winner, noise])
        r = cscv_pbo(mat, n_blocks=8)
        assert r["ok"] is True
        assert 0.0 <= r["pbo"] <= 1.0
        assert r["pbo"] < 0.3

    def test_pure_noise_has_higher_pbo(self):
        rng = np.random.default_rng(2)
        mat = rng.normal(0.0, 0.01, (800, 6))
        r = cscv_pbo(mat, n_blocks=8)
        assert r["ok"] is True
        assert r["pbo"] > 0.3  # 纯噪声里选出来的一般不会持续最好


class TestWalkForward:
    def test_walk_forward_structure_and_time_order(self):
        df = make_data(300)
        kw = dict(cost_model=CostModel(), a_share_rules=True, code="600519")
        wf = purged_walk_forward(
            df, lambda short_window, long_window: MovingAverageCross(short_window, long_window),
            {"short_window": [3, 5], "long_window": [10, 20]},
            n_splits=3, purge_bars=5, embargo_bars=3, engine_kwargs=kw,
        )
        assert wf["ok"] is True
        assert wf["n_folds"] >= 1
        for f in wf["folds"]:
            assert f["train_end"] <= f["test_start"]
            assert f["n_test"] > 0
        assert "oos_metrics" in wf
        assert "dsr" in wf
        assert wf["total_trials"] == sum(f["n_trials"] for f in wf["folds"])

    def test_walk_forward_dsr_trials_reflect_snooping(self):
        df = make_data(300)
        kw = dict(cost_model=CostModel(), a_share_rules=True, code="600519")
        wf = purged_walk_forward(
            df, lambda short_window, long_window: MovingAverageCross(short_window, long_window),
            {"short_window": [3, 4, 5, 8], "long_window": [10, 15, 20, 30]},
            n_splits=2, purge_bars=2, embargo_bars=2, engine_kwargs=kw,
        )
        assert wf["dsr"]["n_trials"] == wf["total_trials"]


class TestCausalityAudit:
    def test_causal_strategy_passes(self):
        df = make_data(120)
        res = causality_audit(MovingAverageCross(5, 20), df, n_checks=5)
        assert res["ok"] is True, res["mismatches"]

    def test_cheating_strategy_detected(self):
        df = make_data(120, seed=3)
        res = causality_audit(CheatingStrategy(), df, n_checks=6)
        assert res["ok"] is False
        assert res["verdict"] == "LOOKAHEAD_SUSPECT"
        assert len(res["mismatches"]) > 0


class TestPitGuard:
    def test_ceiling_blocks_future_dates(self):
        df = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-02-01"])})
        with pytest.raises(OutOfRangeError):
            check_dataframe_ceiling(df, "2024-01-31")
        # 相等允许通过
        check_dataframe_ceiling(df, "2024-02-01")

    def test_require_on_or_before(self):
        require_on_or_before("2024-06-30", "2024-06-30")
        with pytest.raises(OutOfRangeError):
            require_on_or_before("2024-07-01", "2024-06-30")

    def test_fingerprint_stable_and_changes(self, tmp_path):
        f = tmp_path / "d.csv"
        f.write_text("a,b\n1,2\n", encoding="utf-8")
        fp1 = file_fingerprint(f)
        fp2 = file_fingerprint(f)
        assert fp1 == fp2
        assert len(fp1["sha256_24"]) == 24
        f.write_text("a,b\n1,3\n", encoding="utf-8")
        fp3 = file_fingerprint(f)
        assert fp3["sha256_24"] != fp1["sha256_24"]
