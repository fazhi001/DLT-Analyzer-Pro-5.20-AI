from dlt_analyzer_pro.ai_types import AIConfig, DEFAULT_WEIGHTS
from dlt_analyzer_pro.baseline_guard import BaselineGuardResult
from dlt_analyzer_pro.database import Database
from dlt_analyzer_pro.dynamic_weight import (
    _ensemble_uncertainty,
    _recency_weights,
    evaluate_dynamic_weights,
)
from dlt_analyzer_pro.importer import load_file
from dlt_analyzer_pro.paths import resource_path


def history():
    draws, failures = load_file(resource_path("dlt_history.csv"))
    assert not failures
    return draws


def test_dynamic_weights_are_normalized_and_ranked():
    result = evaluate_dynamic_weights(
        history(),
        periods=3,
        current_weights=DEFAULT_WEIGHTS,
        learning_rate=0.35,
        estimators=30,
        include_ml=False,
    )
    assert result.periods == 3
    assert len(result.rankings) == 4
    assert abs(sum(result.weights.values()) - 1.0) < 1e-6
    assert set(result.weights) == {"bayesian", "markov", "omission", "frequency"}
    assert result.front_model_share == 0.0
    assert result.back_model_share == 0.0
    assert result.confidence == 0.0
    assert "独立选权" in result.guard_notes[0]


def test_default_config_keeps_unvalidated_model_disabled():
    config = AIConfig()
    assert config.zone_model_share("front") == 0.0
    assert config.zone_model_share("back") == 0.0


def test_legacy_guard_flag_cannot_bypass_validated_share():
    disabled = AIConfig(baseline_guard=False)
    validated = AIConfig(
        front_model_share=0.4,
        back_model_share=0.3,
        baseline_guard=False,
    )
    assert disabled.zone_model_share("front") == 0.0
    assert disabled.zone_model_share("back") == 0.0
    assert validated.zone_model_share("front") == 0.4
    assert validated.zone_model_share("back") == 0.3
    assert AIConfig(front_model_share=1.5).zone_model_share("front") == 1.0
    assert AIConfig(back_model_share=-0.5).zone_model_share("back") == 0.0


def test_ten_period_window_falls_back_without_reusing_guard_data(monkeypatch):
    def guard_must_not_run(*args, **kwargs):
        raise AssertionError("small windows must not run the deployment guard")

    monkeypatch.setattr(
        "dlt_analyzer_pro.dynamic_weight.fit_baseline_guard",
        guard_must_not_run,
    )
    result = evaluate_dynamic_weights(
        history(),
        periods=10,
        current_weights=DEFAULT_WEIGHTS,
        estimators=30,
        include_ml=False,
    )
    assert result.periods == 10
    assert result.front_model_share == 0.0
    assert result.back_model_share == 0.0
    assert result.confidence == 0.0
    assert abs(sum(result.front_weights.values()) - 1.0) < 1e-6
    assert abs(sum(result.back_weights.values()) - 1.0) < 1e-6


def test_twenty_period_window_uses_disjoint_selection_and_guard(monkeypatch):
    calls = []

    def record_guard(probabilities, targets, *, picks, **kwargs):
        calls.append((len(probabilities), len(targets), picks))
        return BaselineGuardResult(
            model_share=0.0,
            baseline_share=1.0,
            model_brier=0.1,
            protected_brier=0.1,
            reference_brier=0.1,
            raw_bss=0.0,
            protected_bss=0.0,
            bss_ci_lower=-0.1,
            bss_ci_upper=0.1,
            reason="test guard",
        )

    monkeypatch.setattr(
        "dlt_analyzer_pro.dynamic_weight.fit_baseline_guard",
        record_guard,
    )
    result = evaluate_dynamic_weights(
        history(),
        periods=20,
        current_weights=DEFAULT_WEIGHTS,
        estimators=30,
        include_ml=False,
    )
    assert result.periods == 20
    assert calls == [(10, 10, 5), (10, 10, 2)]
    assert result.confidence > 0.0


def test_insufficient_history_returns_safe_baseline_result():
    result = evaluate_dynamic_weights(
        history()[:90],
        periods=30,
        current_weights=DEFAULT_WEIGHTS,
        include_ml=False,
    )
    assert result.periods == 0
    assert result.rankings == ()
    assert result.front_model_share == 0.0
    assert result.back_model_share == 0.0
    assert result.confidence == 0.0
    assert set(result.weights) == {"bayesian", "markov", "omission", "frequency"}


def test_recency_weights_prioritize_newest_fold():
    weights = _recency_weights(5, 0.90)
    assert abs(weights.sum() - 1.0) < 1e-12
    assert weights[-1] > weights[0]
    assert _recency_weights(5, 1.0).tolist() == [0.2] * 5


def test_model_disagreement_is_reported_as_uncertainty():
    fold = {
        "left": np.array([1.0, 0.0]),
        "right": np.array([0.0, 1.0]),
    }
    assert _ensemble_uncertainty([fold], {"left": 0.5, "right": 0.5}) > 0.4


def test_database_saves_weight_history(tmp_path):
    database = Database(tmp_path / "test.db")
    database.initialize()
    database.save_ai_weight_run("26082", 8, dict(DEFAULT_WEIGHTS), [{"model": "xgboost"}], 0.7)
    row = database.latest_ai_weight_run()
    assert row is not None
    assert row["target_issue"] == "26082"
    assert row["periods"] == 8
    assert row["weights"]["xgboost"] == DEFAULT_WEIGHTS["xgboost"]
import numpy as np
