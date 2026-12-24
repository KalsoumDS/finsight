"""
Unit tests for FinSight RiskEngine.

Tests validate mathematical properties of VaR/CVaR estimators
without requiring live market data (uses synthetic return series).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from core.risk import RiskEngine


@pytest.fixture
def normal_returns() -> pd.Series:
    rng = np.random.default_rng(seed=42)
    return pd.Series(rng.normal(loc=0.0, scale=0.01, size=500))


@pytest.fixture
def risk_engine() -> RiskEngine:
    return RiskEngine(confidence=0.95, horizon=1)


class TestVaRProperties:
    """Mathematical properties that must hold for any valid VaR implementation."""

    def test_var99_greater_than_var95(self, normal_returns):
        """VaR at 99% confidence must be >= VaR at 95% (deeper tail)."""
        engine_95 = RiskEngine(confidence=0.95)
        engine_99 = RiskEngine(confidence=0.99)
        var_95 = engine_95.var_historical(normal_returns)["var_abs"]
        var_99 = engine_99.var_historical(normal_returns)["var_abs"]
        assert var_99 >= var_95, (
            f"VaR 99% ({var_99:.2f}) must be >= VaR 95% ({var_95:.2f})"
        )

    def test_var_positive(self, risk_engine, normal_returns):
        """VaR (loss as positive absolute value) must be positive."""
        result = risk_engine.var_historical(normal_returns)
        assert result["var_abs"] > 0, "Historical VaR should be positive"
        assert result["var_pct"] < 0, "var_pct is a return quantile, must be negative"

    def test_cvar_greater_than_var(self, risk_engine, normal_returns):
        """CVaR (Expected Shortfall) must be at least as severe as VaR."""
        result = risk_engine.var_historical(normal_returns)
        assert result["cvar_pct"] <= result["var_pct"], (
            f"CVaR ({result['cvar_pct']:.4f}) must be <= VaR ({result['var_pct']:.4f})"
        )
        assert result["cvar_abs"] >= result["var_abs"]

    def test_parametric_var_confidence_monotonicity(self, normal_returns):
        """Parametric VaR must be monotonically increasing with confidence level."""
        levels = [0.90, 0.95, 0.99]
        vars_ = [
            RiskEngine(confidence=c).var_parametric(normal_returns)["var_abs"]
            for c in levels
        ]
        for i in range(len(vars_) - 1):
            assert vars_[i] <= vars_[i + 1], (
                f"Parametric VaR must increase with confidence: "
                f"VaR({levels[i]}) = {vars_[i]:.2f}, VaR({levels[i+1]}) = {vars_[i+1]:.2f}"
            )

    def test_monte_carlo_var_shape(self, risk_engine, normal_returns):
        """Monte Carlo VaR must return a finite positive absolute value."""
        result = risk_engine.var_monte_carlo(
            normal_returns, portfolio_value=100_000, n_simulations=2000
        )
        assert result["var_abs"] > 0
        assert np.isfinite(result["var_abs"])
        assert result["n_simulations"] == 2000

    def test_backtest_var_returns_dict(self, risk_engine, normal_returns):
        """VaR backtest must return violation statistics and a p-value."""
        result = risk_engine.backtest_var(normal_returns, window=100)
        assert isinstance(result, dict)
        assert "n_violations" in result
        assert "n_total" in result
        assert "kupiec_pvalue" in result
        assert 0.0 <= result["kupiec_pvalue"] <= 1.0
        assert result["n_total"] > 0

    def test_stress_test_returns_dict(self, risk_engine):
        """Stress test must return a dict with scenario metrics."""
        rng = np.random.default_rng(7)
        stress_returns = pd.DataFrame(
            rng.normal(-0.02, 0.03, size=(60, 3)),
            columns=["AAPL", "MSFT", "GOOGL"],
        )
        weights = np.array([0.4, 0.35, 0.25])
        result = risk_engine.stress_test(
            stress_returns, weights, portfolio_value=100_000, scenario_name="Crash"
        )
        assert isinstance(result, dict)
        assert result["scenario"] == "Crash"
        assert "total_return_pct" in result
        assert "max_drawdown_pct" in result
        assert result["n_days"] == 60

    def test_invalid_confidence_rejected(self):
        """Confidence outside (0, 1) must raise an assertion error."""
        with pytest.raises(AssertionError):
            RiskEngine(confidence=1.5)


class TestComponentVaR:
    """Component VaR tests for multi-asset portfolios."""

    def test_component_var_covers_all_assets(self, risk_engine):
        """Component VaR must return one row per asset."""
        rng = np.random.default_rng(42)
        returns = pd.DataFrame({
            "AAPL": rng.normal(0.001, 0.015, 252),
            "MSFT": rng.normal(0.001, 0.012, 252),
            "GOOGL": rng.normal(0.0008, 0.018, 252),
        })
        weights = np.array([0.4, 0.35, 0.25])
        df = risk_engine.component_var(returns, weights)
        assert list(df.index) == ["AAPL", "MSFT", "GOOGL"]
        assert "component_var_abs" in df.columns
        assert "beta" in df.columns

    def test_portfolio_var_multi_asset(self, risk_engine):
        """Portfolio VaR must accept a returns DataFrame and weights."""
        rng = np.random.default_rng(42)
        returns = pd.DataFrame({
            "AAPL": rng.normal(0.001, 0.015, 252),
            "MSFT": rng.normal(0.001, 0.012, 252),
        })
        weights = np.array([0.6, 0.4])
        result = risk_engine.portfolio_var(returns, weights)
        assert "var_abs" in result
        assert result["var_abs"] > 0
