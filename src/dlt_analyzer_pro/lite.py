"""DLT Lite 7.0.0. Standard library only. Draws are chronological."""
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter

from .database import Database
from .models import Draw
from .paths import resource_path
from .updater import OfficialDrawUpdater, fetch_json

VERSION = "7.0.0"
WINDOWS = (15, 45, 120, 365)


def prepare(path=None):
    db = Database(path)
    db.initialize()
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
    sample = history[-window:]
    counts = Counter(n for row in sample for n in row)
    return [(counts[n] + 30 * picks / pool) / (len(sample) + 30)
            for n in range(1, pool + 1)]


def gain(pred, actual, prior):
    return sum((prior - int(n in actual))**2 - (p - int(n in actual))**2
               for n, p in enumerate(pred, 1)) / len(pred)


def zone(history, pool, picks, rng):
    prior = picks / pool
    # Choose only on earlier folds. Freeze that choice for the final 40 checks.
    start = max(30, len(history) - 120)
    split = len(history) - 40
    winner, skill, enabled = 0, None, False
    probs = [prior] * pool
    if split - start >= 40:
        def gains(window, a, b):
            return [gain(rates(history[:t], window, pool, picks), history[t], prior)
                    for t in range(a, b)]
        score, winner = max((statistics.mean(gains(w, start, split)), w) for w in WINDOWS)
        held = gains(winner, split, len(history))
        delta = statistics.mean(held)
        skill = delta / (prior * (1 - prior))
        enabled = score > 0 and delta > 2 * statistics.stdev(held) / math.sqrt(len(held))
        if enabled:
            probs = rates(history, winner, pool, picks)
    # Fixed seed for each issue. Refreshing does not cherry-pick a new result.
    choices = list(range(1, pool + 1))
    numbers = []
    for _ in range(picks):
        n = rng.choices(choices, weights=probs)[0]
        probs.pop(choices.index(n))
        choices.remove(n)
        numbers.append(n)
    return dict(numbers=sorted(numbers), window=winner, skill=skill, enabled=enabled)


def analyze(draws):
    rng = random.Random("DLT7-" + draws[-1].issue)
    return {key: zone([getattr(d, key) for d in draws], pool, picks, rng)
            for key, pool, picks in (("front", 35, 5), ("back", 12, 2))}


def snapshot(db, verified=False):
    draws = db.all_draws()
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


def sync(db, fetcher=None):
    if fetcher is None:
        import sys
        if sys.platform == "win32":
            from .lite_windows import fetch as fetcher
        else:
            fetcher = fetch_json
    updater = OfficialDrawUpdater(db, fetcher)
    outcome = updater.update()
    if outcome.latest_remote_issue != db.all_draws()[-1].issue:
        raise ValueError("官网期号与本地不一致")
    return snapshot(db, True)
