from dataclasses import replace

import numpy as np

from dlt_analyzer_pro import competition
from dlt_analyzer_pro.ai_types import AIConfig
from dlt_analyzer_pro.dynamic_weight import tune_weights
from dlt_analyzer_pro.models import Draw


def test_tuning_selects_stable_winner_and_can_abstain():
    y = np.array([1., 0.])
    folds = [{"good": y, "bad": 1-y}] * 16
    weights, size = tune_weights(folds, [y]*16, ("good", "bad"), 1)
    assert size == 1
    np.testing.assert_allclose(weights, [1, 0])
    _, size = tune_weights(folds, [y]*16, ("bad",), 1)
    assert size == 0


def test_cache_and_fail_closed(tmp_path, monkeypatch):
    calls = []
    fn = competition.evaluate_dynamic_weights

    def track(draws, **options):
        calls.append(len(draws))
        return fn(draws, **options)

    monkeypatch.setattr(competition, "evaluate_dynamic_weights", track)
    draws = [Draw("25001", None, (1, 2, 3, 4, 5), (1, 2))]
    config = AIConfig(front_model_share=1)
    first = competition.evaluate(draws, config, tmp_path)
    assert competition.evaluate(draws, config, tmp_path) == first
    assert competition.deploy(config, first).front_model_share == 0
    competition.evaluate(draws, replace(config, seed=77), tmp_path)
    draws[0] = replace(draws[0], back=(3, 4))
    competition.evaluate(draws, replace(config, seed=77), tmp_path)
    assert calls == [1, 1, 1]
