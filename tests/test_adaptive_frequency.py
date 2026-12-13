import numpy as np
from dlt_analyzer_pro.ai_models import adaptive_frequency


def test_short_history_is_neutral():
    rates, weights = adaptive_frequency(np.eye(35), 1)
    np.testing.assert_allclose(rates, 1 / 35)
    assert weights == {0: 1.0}


def test_predictable_history_gets_weight():
    for pool, picks in [(35, 5), (12, 2)]:
        data = np.zeros((200, pool))
        data[:, :picks] = 1
        rates, weights = adaptive_frequency(data, picks)
        assert weights[0] < 0.1
        assert np.isclose(sum(weights.values()), 1)
        assert np.isclose(rates.sum(), picks)
        assert rates[:picks].min() > 4 * picks / pool
        assert rates[picks:].max() < picks / pool


def test_balanced_rotation_rejects_spurious_frequency():
    data = np.tile(np.eye(12), (15, 1))
    rates, weights = adaptive_frequency(data, 1)
    assert weights[0] == 1
    np.testing.assert_allclose(rates, 1 / 12)
