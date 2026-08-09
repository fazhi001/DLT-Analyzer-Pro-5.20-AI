from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from dlt_analyzer_pro.database import Database
from dlt_analyzer_pro.digit_backtest import rolling_digit_backtest
from dlt_analyzer_pro.digit_model import (
    DigitPredictionEngine,
    digit_analysis_rows,
    prediction_brief,
)
from dlt_analyzer_pro.digit_updater import (
    OfficialDigitUpdater,
    build_pl5_api_url,
    derive_pl3,
    parse_pl5_record,
    parse_pl5_payload,
)
from dlt_analyzer_pro.digit_ui import DigitGamesWindow
from dlt_analyzer_pro.models import DigitDraw
from dlt_analyzer_pro.updater import UpdateError


def make_draws(game: str, count: int = 140) -> list[DigitDraw]:
    positions = 3 if game == "pl3" else 5
    start = date(2025, 1, 1)
    draws: list[DigitDraw] = []
    for index in range(count):
        digits = tuple((index * (position + 2) + position * 3 + index // 7) % 10 for position in range(positions))
        draws.append(
            DigitDraw(
                game=game,
                issue=str(25001 + index),
                draw_date=start + timedelta(days=index),
                digits=digits,
            )
        )
    return draws


def test_digit_database_isolated(tmp_path: Path):
    database = Database(tmp_path / "test.db")
    database.initialize()
    pl5 = make_draws("pl5", 8)
    pl3 = [derive_pl3(draw) for draw in pl5]
    assert database.upsert_digit_draws(pl5) == 8
    assert database.upsert_digit_draws(pl3) == 8
    assert database.digit_draw_count("pl5") == 8
    assert database.digit_draw_count("pl3") == 8
    assert database.all_digit_draws("pl3")[0].digits == pl5[0].digits[:3]


def test_official_payload_and_sync(tmp_path: Path):
    assert "gameNo=350133" in build_pl5_api_url(1)
    payload = {
        "success": True,
        "value": {
            "list": [
                {
                    "lotteryDrawNum": "26194",
                    "lotteryDrawResult": "7 0 1 0 6",
                    "lotteryDrawStatus": 20,
                    "lotteryDrawTime": "2026-07-23",
                }
            ]
        },
    }
    assert parse_pl5_payload(payload)[0].digits == (7, 0, 1, 0, 6)
    database = Database(tmp_path / "test.db")
    database.initialize()
    updater = OfficialDigitUpdater(database, fetcher=lambda _url: payload)
    result = updater.sync_all("26194", max_pages=1)
    assert result.pl5_added == 1
    assert result.pl3_added == 1
    assert database.all_digit_draws("pl3")[0].digits == (7, 0, 1)


def official_pl5_record(issue: str, result: str = "7 0 1 0 6") -> dict:
    return {
        "lotteryDrawNum": issue,
        "lotteryDrawResult": result,
        "lotteryDrawStatus": 20,
        "lotteryDrawTime": "2026-07-23",
    }


def official_pl5_payload(*records: dict) -> dict:
    return {"success": True, "value": {"list": list(records)}}


def test_official_digit_payload_rejects_invalid_active_rows():
    with pytest.raises(UpdateError, match="26193"):
        parse_pl5_payload(
            official_pl5_payload(
                official_pl5_record("26194"),
                official_pl5_record("26193", "bad data"),
            )
        )


def test_official_digit_payload_rejects_malformed_list():
    with pytest.raises(UpdateError, match="list"):
        parse_pl5_payload({"success": True, "value": {"list": {}}})


def test_digit_full_sync_requires_requested_start_boundary(tmp_path: Path):
    database = Database(tmp_path / "test.db")
    database.initialize()
    page = official_pl5_payload(
        official_pl5_record("26194"),
        official_pl5_record("26193"),
        official_pl5_record("26192"),
    )

    with pytest.raises(UpdateError, match="26191"):
        OfficialDigitUpdater(database, fetcher=lambda _url: page).sync_all(
            "26191", max_pages=1
        )

    assert database.digit_draw_count("pl5") == 0
    assert database.digit_draw_count("pl3") == 0


def test_digit_full_sync_rejects_issue_gaps(tmp_path: Path):
    database = Database(tmp_path / "test.db")
    database.initialize()
    page = official_pl5_payload(
        official_pl5_record("26194"),
        official_pl5_record("26192"),
        official_pl5_record("26191"),
    )

    with pytest.raises(UpdateError, match="26193"):
        OfficialDigitUpdater(database, fetcher=lambda _url: page).sync_all(
            "26191", max_pages=1
        )

    assert database.digit_draw_count("pl5") == 0
    assert database.digit_draw_count("pl3") == 0


def test_digit_incremental_update_retries_gap_before_writing(tmp_path: Path):
    database = Database(tmp_path / "test.db")
    database.initialize()
    existing = parse_pl5_record(official_pl5_record("26192"))
    database.upsert_digit_draw_batches([existing], [derive_pl3(existing)])

    incomplete = official_pl5_payload(
        official_pl5_record("26194"),
        official_pl5_record("26192"),
    )
    with pytest.raises(UpdateError, match="26193"):
        OfficialDigitUpdater(database, fetcher=lambda _url: incomplete).update(
            max_pages=1
        )
    assert database.latest_digit_issue("pl5") == "26192"

    complete = official_pl5_payload(
        official_pl5_record("26194"),
        official_pl5_record("26193"),
        official_pl5_record("26192"),
    )
    result = OfficialDigitUpdater(database, fetcher=lambda _url: complete).update(
        max_pages=1
    )
    assert result.pl5_added == 2
    assert result.pl3_added == 2
    assert database.latest_digit_issue("pl5") == "26194"


def test_related_digit_batches_rollback_together(tmp_path: Path, monkeypatch):
    database = Database(tmp_path / "test.db")
    database.initialize()
    pl5 = make_draws("pl5", 2)
    pl3 = [derive_pl3(draw) for draw in pl5]
    original = Database._upsert_digit_rows
    calls = 0

    def fail_after_second_batch(con, rows):
        nonlocal calls
        calls += 1
        original(con, rows)
        if calls == 2:
            raise RuntimeError("simulated second-batch failure")

    monkeypatch.setattr(Database, "_upsert_digit_rows", staticmethod(fail_after_second_batch))

    with pytest.raises(RuntimeError, match="second-batch"):
        database.upsert_digit_draw_batches(pl5, pl3)

    assert database.digit_draw_count("pl5") == 0
    assert database.digit_draw_count("pl3") == 0


def test_digit_prediction_and_analysis(tmp_path: Path):
    draws = make_draws("pl5", 140)
    engine = DigitPredictionEngine("pl5", model_base_dir=tmp_path / "models")
    predictions = engine.generate(draws, count=12, use_ml=False)
    assert len(predictions) == 12
    assert all(len(item.digits) == 5 for item in predictions)
    assert len({item.digits for item in predictions}) == 12
    rows = digit_analysis_rows(draws)
    assert len(rows) == 50
    summary = prediction_brief(predictions)
    assert "已生成 12 注候选" in summary
    assert predictions[0].number_text in summary


def test_digit_model_training_is_position_specific(tmp_path: Path):
    draws = make_draws("pl3", 150)
    engine = DigitPredictionEngine("pl3", model_base_dir=tmp_path / "models")
    report = engine.train_models(draws, force=True)
    assert len(report.statuses) == 3
    assert {status.position for status in report.statuses} == {0, 1, 2}


def test_digit_rolling_backtest():
    draws = make_draws("pl3", 100)
    result = rolling_digit_backtest(draws, periods=20, use_ml=False)
    assert result.evaluated == 20
    assert len(result.position_model_rates) == 3
    assert 0 <= result.model_average_hits <= 3


def test_digit_importer_position_columns_and_leading_zero(tmp_path: Path):
    from dlt_analyzer_pro.digit_importer import load_digit_file

    pl3_path = tmp_path / "pl3.csv"
    pl3_path.write_text("期号,开奖日期,百位,十位,个位\n26195,2026-07-24,0,2,7\n", encoding="utf-8-sig")
    draws, failures = load_digit_file(pl3_path, "pl3")
    assert not failures
    assert draws[0].digits == (0, 2, 7)

    pl5_path = tmp_path / "pl5.csv"
    pl5_path.write_text("期号,开奖日期,开奖号码\n26195,2026-07-24,02719\n", encoding="utf-8-sig")
    draws, failures = load_digit_file(pl5_path, "pl5")
    assert not failures
    assert draws[0].digits == (0, 2, 7, 1, 9)


def test_digit_worker_failure_callback_survives_exception_cleanup():
    class DeferredWindow:
        def __init__(self):
            self.callbacks = []

        def after(self, _delay, callback):
            self.callbacks.append(callback)

    controller = object.__new__(DigitGamesWindow)
    controller.window = DeferredWindow()
    failures = []
    controller._fail_task = lambda message, manual: failures.append((message, manual))

    try:
        raise RuntimeError("network unavailable")
    except RuntimeError as exc:
        controller._defer_task_failure(f"同步失败：{exc}", True)

    assert failures == []
    assert len(controller.window.callbacks) == 1
    controller.window.callbacks[0]()
    assert failures == [("同步失败：network unavailable", True)]
