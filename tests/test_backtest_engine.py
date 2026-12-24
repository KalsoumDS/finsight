"""
Unit tests for FinSight BacktestEngine.

Validates strategy simulation properties: no look-ahead bias,
proper Sharpe/Sortino computation, and transaction cost impact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from core.backtest import BacktestEngine


@pytest.fixture
def returns() -> pd.Series:
    """Deterministic return series with realistic market noise."""
    rng = np.random.default_rng(seed=0)
    rets = rng.normal(0.0005, 0.01, 500)
    return pd.Series(rets, index=pd.date_range("2020-01-01", periods=500, freq="B"))


@pytest.fixture
def signals(returns) -> pd.Series:
    """Alternating long/short signals aligned with the returns index."""
    sigs = pd.Series(
        [1 if i % 3 != 0 else -1 for i in range(len(returns))],
        index=returns.index,
    )
    return sigs


@pytest.fixture
def engine() -> BacktestEngine:
    return BacktestEngine()


class TestBacktestEngine:

    def test_sharpe_ratio_is_finite(self, engine, returns, signals):
        """Sharpe ratio must be a finite real number."""
        result = engine.run(returns, signals)
        sharpe = result["strategy_metrics"]["sharpe_ratio"]
        assert np.isfinite(sharpe), "Sharpe ratio must be finite"

    def test_max_drawdown_negative_or_zero(self, engine, returns, signals):
        """Maximum drawdown must be <= 0 (loss expressed as negative)."""
        result = engine.run(returns, signals)
        max_dd = result["strategy_metrics"]["max_drawdown_pct"]
        assert max_dd <= 0, f"Max drawdown must be <= 0, got {max_dd:.4f}"

    def test_win_rate_bounds(self, engine, returns, signals):
        """Win rate must be in [0, 100] percent."""
        result = engine.run(returns, signals)
        win_rate = result["strategy_metrics"]["win_rate_pct"]
        assert 0.0 <= win_rate <= 100.0

    def test_sortino_ratio_finite(self, engine, returns, signals):
        """Sortino ratio must be a finite real number."""
        result = engine.run(returns, signals)
        sortino = result["strategy_metrics"]["sortino_ratio"]
        assert np.isfinite(sortino)

    def test_result_contains_required_keys(self, engine, returns, signals):
        """Backtest result must include all standard institutional metrics."""
        result = engine.run(returns, signals)
        metrics = result["strategy_metrics"]
        required = {"sharpe_ratio", "max_drawdown_pct", "win_rate_pct"}
        missing = required - set(metrics.keys())
        assert not missing, f"Missing required metrics: {missing}"
        assert "benchmark_metrics" in result
        assert "strategy_returns" in result
        assert "n_trades" in result

    def test_transaction_costs_reduce_returns(self, returns, signals):
        """Adding transaction costs must reduce or equal net return."""
        engine_no_cost = BacktestEngine(transaction_cost=0.0, slippage=0.0)
        engine_with_cost = BacktestEngine(transaction_cost=0.001, slippage=0.0005)
        result_no_cost = engine_no_cost.run(returns, signals)
        result_with_cost = engine_with_cost.run(returns, signals)
        ret_no_cost = result_no_cost["strategy_metrics"]["total_return_pct"]
        ret_with_cost = result_with_cost["strategy_metrics"]["total_return_pct"]
        assert ret_no_cost >= ret_with_cost, (
            "Transaction costs should reduce or maintain returns, never increase them"
        )
        assert result_with_cost["total_costs"] > 0

    def test_signals_shifted_avoid_lookahead(self, returns, signals):
        """Engine must shift signals by one day (no look-ahead bias)."""
        result = BacktestEngine().run(returns, signals)
        used_signals = result["signals"]
        # First observation must be flat because of the shift
        assert used_signals.iloc[0] == 0
