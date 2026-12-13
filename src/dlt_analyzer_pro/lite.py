"""DLT Lite 7.1.0. Standard library only. Draws are chronological."""
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter

from . import __version__
from .database import Database
from .models import Draw
from .paths import resource_path
from .updater import OfficialDrawUpdater, fetch_json

VERSION = __version__
WINDOWS = (15, 45, 120, 365)


def prepare(path=None):
    db = Database(path)
    db.initialize()
    healthy, detail = db.integrity_check()
    if not healthy:
        raise RuntimeError(f"数据库校验失败：{detail}")
    if not db.draw_count():
        with resource_path("dlt_history.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.reader(stream))[1:]
        db.upsert_draws([Draw(r[0], None, tuple(map(int, r[2:7])), tuple(map(int, r[7:])))
                         for r in rows])
    with db.connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS lite_history (
            issue TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, result TEXT NOT NULL,
            created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return db


def rates(history, window, pool, picks):
    if window == 0:
        # 6.0 Bayesian posterior, retaining the marginal probability scale.
        counts = [0.0] * pool
        total = 20.0
        for age, row in enumerate(reversed(history[-850:])):
            weight = 0.992 ** age
            total += weight
            for n in row:
                counts[n - 1] += weight
        return [(x + 20 * picks / pool) / total for x in counts]
    sample = history[-window:]
    counts = Counter(n for row in sample for n in row)
    return [(counts[n] + 30 * picks / pool) / (len(sample) + 30)
            for n in range(1, pool + 1)]


def gain(pred, actual, prior):
    return sum((prior - int(n in actual))**2 - (p - int(n in actual))**2
               for n, p in enumerate(pred, 1)) / len(pred)


def guard(folds, truth, prior):
    """6.0 baseline guard on inclusion probabilities. Constant baseline loss."""
    gains = [gain(p, y, prior) for p, y in zip(folds, truth, strict=True)]
    reference = prior * (1 - prior)
    delta = statistics.mean(gains)
    boot = random.Random(20260721)
    samples = sorted(sum(boot.choices(gains, k=len(gains))) / len(gains) / reference
                     for _ in range(2000))
    interval = [samples[49], samples[1950]]
    # Minimize squared error along the segment from uniform to the model.
    numerator = denominator = 0.0
    for pred, actual in zip(folds, truth):
        for n, value in enumerate(pred, 1):
            numerator += (value - prior) * (int(n in actual) - prior)
            denominator += (value - prior) ** 2
    share = 0.0
    if (denominator > 1e-15 and interval[0] > 0 and
            delta > 2 * statistics.stdev(gains) / math.sqrt(len(gains))):
        share = min(1.0, max(0.0, numerator / denominator))
    return delta / reference, interval, share


def zone(history, pool, picks, rng):
    prior = picks / pool
    start = max(30, len(history) - 120)
    split = len(history) - 40
    winner, skill, interval, share = None, None, None, 0.0
    probs = [prior] * pool
    if split - start >= 40:
        def quality(w):
            return statistics.mean(gain(rates(history[:t], w, pool, picks), history[t], prior)
                                   for t in range(start, split))
        winner = max((*WINDOWS, 0), key=quality)
        held = [rates(history[:t], winner, pool, picks) for t in range(split, len(history))]
        skill, interval, share = guard(held, history[split:], prior)
        if quality(winner) <= 0:
            share = 0.0
        if share:
            probs = [prior + share * (p - prior) for p in rates(history, winner, pool, picks)]
    # Fixed seed for each issue. Refreshing does not cherry-pick a new result.
    choices = list(range(1, pool + 1))
    numbers = []
    for _ in range(picks):
        n = rng.choices(choices, weights=probs)[0]
        probs.pop(choices.index(n))
        choices.remove(n)
        numbers.append(n)
    return dict(numbers=sorted(numbers), window=winner, skill=skill, enabled=share > 0,
                interval=interval, share=share)


def analyze(draws):
    rng = random.Random("DLT7-" + draws[-1].issue)
    return {key: zone([getattr(d, key) for d in draws], pool, picks, rng)
            for key, pool, picks in (("front", 35, 5), ("back", 12, 2))}


def audit(draws):
    previous = 0
    last_date = None
    for draw in draws:
        draw.validate()
        if (len(draw.issue) != 5 or not draw.issue.isdecimal()
                or int(draw.issue) <= previous or draw.issue.endswith("000")):
            raise ValueError(f"期号异常或重复：{draw.issue}")
        previous = int(draw.issue)
        if draw.draw_date:
            if last_date and draw.draw_date < last_date:
                raise ValueError(f"开奖日期倒序：{draw.issue}")
            last_date = draw.draw_date


def snapshot(db, verified=False):
    draws = db.all_draws()
    audit(draws)
    latest = draws[-1].issue
    digest = hashlib.sha256((VERSION + repr(draws)).encode()).hexdigest()
    with db.connect() as con:
        row = con.execute("SELECT * FROM lite_history WHERE issue=?", (latest,)).fetchone()
        result = json.loads(row["result"]) if row and row["fingerprint"] == digest else analyze(draws)
        if verified:
            con.execute("INSERT OR IGNORE INTO lite_history(issue,fingerprint,result) VALUES(?,?,?)",
                        (latest, digest, json.dumps(result)))
        records = con.execute("SELECT issue,result FROM lite_history ORDER BY issue DESC").fetchall()
    following = {a.issue: b for a, b in zip(draws, draws[1:])
                 if int(b.issue) == int(a.issue) + 1 or
                 (int(b.issue[:2]) == int(a.issue[:2]) + 1 and b.issue.endswith("001"))}
    reviews = []
    for row in records:
        actual = following.get(row["issue"])
        if actual:
            saved = json.loads(row["result"])
            hits = [len(set(saved[k]["numbers"]).intersection(getattr(actual, k)))
                    for k in ("front", "back")]
            reviews.append((actual.issue, *hits))
    return latest, len(draws), result, reviews


class CheckedUpdater(OfficialDrawUpdater):
    def _fetch_range(self, start_issue, end_issue, max_pages):
        batch, latest, pages = super()._fetch_range(start_issue, end_issue, max_pages)
        merged = {d.issue: d for d in self.database.all_draws()}
        merged.update((d.issue, d) for d in batch)
        audit([merged[key] for key in sorted(merged)])
        if latest and latest != max(merged):
            raise ValueError("官网期号早于本地记录")
        return batch, latest, pages


def sync(db, fetcher=None):
    if fetcher is None:
        import sys
        if sys.platform == "win32":
            from .lite_windows import fetch as fetcher
        else:
            fetcher = fetch_json
    db.automatic_backup(db.path.parent / "lite-backups", retention=5)
    updater = CheckedUpdater(db, fetcher)
    outcome = updater.update()
    if outcome.latest_remote_issue != db.all_draws()[-1].issue:
        raise ValueError("官网期号与本地不一致")
    return snapshot(db, True)
