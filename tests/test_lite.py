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
