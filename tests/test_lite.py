import random

import pytest

from dlt_analyzer_pro.lite import prepare, snapshot, sync, zone
from dlt_analyzer_pro.models import Draw


def test_lite_sync_and_review(tmp_path):
    db = prepare(tmp_path / "test.db")
    base = snapshot(db)
    assert base[1] >= 800
    assert base == snapshot(db)
    for key, count, pool in (("front", 5, 35), ("back", 2, 12)):
        numbers = base[2][key]["numbers"]
        assert len(set(numbers)) == count
        assert 1 <= min(numbers) <= max(numbers) <= pool

    def offline(_):
        raise TimeoutError

    with pytest.raises(TimeoutError):
        sync(db, offline)
    with db.connect() as con:
        assert con.execute("SELECT COUNT(*) FROM lite_history").fetchone()[0] == 0

    def fetch(_):
        rows = [dict(lotteryDrawNum=d.issue, lotteryDrawTime="2026-01-10",
                     lotteryDrawResult=" ".join(map(str, d.front + d.back)))
                for d in db.all_draws()[-50:]]
        return {"success": True, "value": {"list": rows}}

    first = sync(db, fetch)
    assert first == sync(db, fetch)
    with db.connect() as con:
        assert con.execute("SELECT COUNT(*) FROM lite_history").fetchone()[0] == 1
    next_id = str(int(first[0]) + 1)
    db.upsert_draws([Draw(next_id, None, tuple(first[2]["front"]["numbers"]),
                          tuple(first[2]["back"]["numbers"]))])
    assert snapshot(db)[3] == [(next_id, 5, 2)]


def test_lite_gate():
    fixed = [(1, 2)] * 240
    assert zone(fixed, 12, 2, random.Random(42))["enabled"]
    switched = fixed[:-40] + [(3 + 2*(i % 5), 4 + 2*(i % 5)) for i in range(40)]
    assert not zone(switched, 12, 2, random.Random(42))["enabled"]
    assert zone(fixed[:25], 12, 2, random.Random(42))["skill"] is None


def test_guard_rejects_wrong_predictions_and_shrinks_overconfidence():
    from dlt_analyzer_pro.lite import guard

    bad = guard([[0., 1.]] * 40, [(1,)] * 40, 0.5)
    assert bad[0] < 0 and bad[1][1] < 0 and bad[2] == 0
    folds = [[1., 0.]] * 40
    actual = [(1,)] * 36 + [(2,)] * 4
    skill, interval, share = guard(folds, actual, 0.5)
    assert skill == pytest.approx(0.6)
    assert interval[0] > 0 and share == pytest.approx(0.8)
    assert guard(folds, actual, 0.5) == (skill, interval, share)


def test_lite_bayesian_matches_decayed_prior():
    from dlt_analyzer_pro.lite import rates

    values = rates([(1,), (2,)], 0, 3, 1)
    assert sum(values) == pytest.approx(1)
    assert values[1] == pytest.approx((20 / 3 + 1) / (21 + 0.992))
    assert values[1] > values[0] > values[2]


def test_lite_no_lookahead_in_window_choice():
    prefix = [(1, 2)] * 150
    a = zone(prefix + [(1, 2)] * 40, 12, 2, random.Random(1))
    b = zone(prefix + [(3, 4)] * 40, 12, 2, random.Random(1))
    assert a["window"] == b["window"]
    assert a["enabled"] and not b["enabled"]


def test_invalid_batch_is_rejected_before_write_and_backup_verified(tmp_path):
    from dlt_analyzer_pro.lite import audit
    from dlt_analyzer_pro.database import Database

    db = prepare(tmp_path / "sample.db")
    original = db.all_draws()
    with pytest.raises(ValueError):
        audit([original[0], original[0]])

    def reversed_dates(_):
        return {"success": True, "value": {"list": [
            dict(lotteryDrawNum=d.issue, lotteryDrawResult=" ".join(map(str, d.front + d.back)),
                 lotteryDrawTime="2026-01-01" if d == original[-1] else "2026-01-02")
            for d in original[-50:]]}}

    for _ in range(2):
        with pytest.raises(ValueError, match="日期倒序"):
            sync(db, reversed_dates)
    assert db.all_draws() == original
    backups = db.list_backups(tmp_path / "lite-backups")
    assert len(backups) == 1
    assert Database(backups[0]).integrity_check()[0]
    assert Database(backups[0]).all_draws() == original
