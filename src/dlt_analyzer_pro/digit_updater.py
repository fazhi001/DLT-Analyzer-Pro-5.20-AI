from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable
from urllib.parse import urlencode

from .database import Database
from .models import DigitDraw
from .updater import API_URL, SOURCE_NAME, UpdateError, fetch_json, find_issue_gaps


# ``35`` is the API identifier for 排列三.  The official history endpoint
# uses ``350133`` for 排列五; using 35 returns three-digit records that are
# correctly rejected by the PL5 parser but leaves an empty local history.
PL5_GAME_NO = "350133"
PL5_SOURCE_PAGE_URL = "https://www.lottery.gov.cn/kj/kjlb.html?plw"
DEFAULT_START_ISSUE = "04001"
INCREMENTAL_LOOKBACK_DRAWS = 50


@dataclass(frozen=True, slots=True)
class DigitUpdateResult:
    fetched: int
    pl5_added: int
    pl5_updated: int
    pl3_added: int
    pl3_updated: int
    latest_remote_issue: str | None
    checked_pages: int
    full_sync: bool
    source_name: str = SOURCE_NAME


def build_pl5_api_url(page_no: int, page_size: int = 100) -> str:
    query = urlencode(
        {
            "gameNo": PL5_GAME_NO,
            "provinceId": "0",
            "pageSize": str(max(1, min(int(page_size), 100))),
            "isVerify": "1",
            "pageNo": str(max(1, int(page_no))),
        }
    )
    return f"{API_URL}?{query}"


def parse_pl5_record(record: dict) -> DigitDraw:
    issue = str(record.get("lotteryDrawNum", "")).strip()
    result = str(record.get("lotteryDrawResult", "")).strip()
    draw_time = str(record.get("lotteryDrawTime", "")).strip()
    if len(issue) != 5 or not issue.isdigit():
        raise UpdateError(f"无效期号：{issue or '空值'}")
    try:
        values = [int(value) for value in result.replace(",", " ").split() if value]
    except ValueError as exc:
        raise UpdateError(f"{issue} 的排列5开奖号码包含非数字内容") from exc
    if len(values) != 5:
        raise UpdateError(f"{issue or '未知期号'} 的排列5开奖号码不是5位")

    if not draw_time:
        raise UpdateError(f"{issue} 缺少开奖日期")
    try:
        parsed_date = datetime.strptime(draw_time[:10], "%Y-%m-%d").date()
    except ValueError as exc:
        raise UpdateError(f"{issue} 的开奖日期无法识别：{draw_time}") from exc

    draw = DigitDraw(game="pl5", issue=issue, draw_date=parsed_date, digits=tuple(values))
    draw.validate()
    return draw


def parse_pl5_payload(payload: dict) -> list[DigitDraw]:
    if payload.get("success") is False:
        message = payload.get("errorMessage") or payload.get("message") or "未知错误"
        raise UpdateError(f"中国体彩网接口返回失败：{message}")
    value = payload.get("value")
    if not isinstance(value, dict):
        raise UpdateError("中国体彩网排列5接口缺少 value 数据")
    records = value.get("list")
    if records is None:
        records = []
    if not isinstance(records, list):
        raise UpdateError("中国体彩网排列5接口 list 数据格式异常")

    draws: list[DigitDraw] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise UpdateError(f"中国体彩网排列5第 {index} 条记录不是对象")
        status = record.get("lotteryDrawStatus")
        if status not in (None, 20, "20"):
            continue
        try:
            draws.append(parse_pl5_record(record))
        except (ValueError, UpdateError) as exc:
            issue = str(record.get("lotteryDrawNum", "")).strip() or "未知期号"
            raise UpdateError(
                f"中国体彩网排列5记录 {issue} 校验失败：{exc}"
            ) from exc
    return draws


def derive_pl3(draw: DigitDraw) -> DigitDraw:
    if draw.game != "pl5" or len(draw.digits) != 5:
        raise ValueError("排列3只能由有效的排列5记录生成")
    result = DigitDraw(
        game="pl3",
        issue=draw.issue,
        draw_date=draw.draw_date,
        digits=tuple(draw.digits[:3]),
    )
    result.validate()
    return result


class OfficialDigitUpdater:
    """Synchronize PL5 history and derive PL3 from the same official draw."""

    def __init__(
        self,
        database: Database,
        fetcher: Callable[[str], dict] = fetch_json,
    ) -> None:
        self.database = database
        self.fetcher = fetcher

    def update(self, max_pages: int = 30) -> DigitUpdateResult:
        existing = sorted(
            self.database.all_digit_draws("pl5"),
            key=lambda draw: int(draw.issue),
        )
        recent = existing[-INCREMENTAL_LOOKBACK_DRAWS:]
        lower_bound = int(recent[0].issue) if recent else int(DEFAULT_START_ISSUE)
        return self._sync(lower_bound, max_pages=max_pages, full_sync=False)

    def sync_all(
        self,
        start_issue: str = DEFAULT_START_ISSUE,
        max_pages: int = 100,
    ) -> DigitUpdateResult:
        text = str(start_issue).strip()
        if len(text) != 5 or not text.isdigit():
            raise ValueError(f"无效期号：{start_issue}")
        return self._sync(int(text), max_pages=max_pages, full_sync=True)

    def _sync(
        self,
        start_issue: int,
        max_pages: int,
        full_sync: bool,
    ) -> DigitUpdateResult:
        existing_pl5 = {
            draw.issue: draw for draw in self.database.all_digit_draws("pl5")
        }
        existing_pl3 = {
            draw.issue: draw for draw in self.database.all_digit_draws("pl3")
        }
        collected: dict[str, DigitDraw] = {}
        latest_remote: str | None = None
        checked_pages = 0

        for page_no in range(1, max(1, int(max_pages)) + 1):
            payload = self.fetcher(build_pl5_api_url(page_no))
            checked_pages += 1
            page_draws = parse_pl5_payload(payload)
            if not page_draws:
                break
            if latest_remote is None:
                latest_remote = max((draw.issue for draw in page_draws), key=int)
            smallest = min(int(draw.issue) for draw in page_draws)
            for draw in page_draws:
                if int(draw.issue) >= start_issue:
                    collected[draw.issue] = draw
            if smallest <= start_issue:
                break

        pl5_draws = sorted(collected.values(), key=lambda item: int(item.issue))
        if not pl5_draws or latest_remote is None:
            operation = "历史" if full_sync else "增量"
            raise UpdateError(f"中国体彩网没有返回排列5{operation}数据")
        if pl5_draws:
            issues = {draw.issue for draw in pl5_draws}
            expected_start = f"{start_issue:05d}"
            expected_end = latest_remote
            if expected_start not in issues or expected_end not in issues:
                operation = "全量" if full_sync else "增量"
                raise UpdateError(
                    f"排列5{operation}数据边界不完整；要求 "
                    f"{expected_start}—{expected_end}，"
                    f"实际最早为 {min(issues, key=int)}"
                )
            effective_end = int(expected_end)
            gaps = find_issue_gaps(issues, start_issue, effective_end)
            if gaps:
                preview = "、".join(gaps[:10])
                suffix = "等" if len(gaps) > 10 else ""
                operation = "全量" if full_sync else "增量"
                raise UpdateError(
                    f"排列5{operation}数据存在 {len(gaps)} 个期号缺口："
                    f"{preview}{suffix}；本次未写入"
                )
        pl3_draws = [derive_pl3(draw) for draw in pl5_draws]

        pl5_added = sum(draw.issue not in existing_pl5 for draw in pl5_draws)
        pl3_added = sum(draw.issue not in existing_pl3 for draw in pl3_draws)
        pl5_updated = sum(
            draw.issue in existing_pl5 and existing_pl5[draw.issue] != draw
            for draw in pl5_draws
        )
        pl3_updated = sum(
            draw.issue in existing_pl3 and existing_pl3[draw.issue] != draw
            for draw in pl3_draws
        )
        if pl5_draws:
            self.database.upsert_digit_draw_batches(pl5_draws, pl3_draws)

        return DigitUpdateResult(
            fetched=len(pl5_draws),
            pl5_added=pl5_added,
            pl5_updated=pl5_updated,
            pl3_added=pl3_added,
            pl3_updated=pl3_updated,
            latest_remote_issue=latest_remote,
            checked_pages=checked_pages,
            full_sync=full_sync,
        )
