"""Run with src on PYTHONPATH. Compare raw frequency estimates before ensemble scaling."""
import csv
from pathlib import Path

import numpy as np
from dlt_analyzer_pro.ai_models import adaptive_frequency


def compare(data, picks):
    losses = []
    neutral = 0
    for t in range(len(data) - 200, len(data)):
        history = data[max(0, t - 850):t]
        decay = 0.985 ** np.arange(len(history) - 1, -1, -1)
        old = 0.55 * np.average(history, axis=0, weights=decay) + 0.45 * history[-30:].mean(0)
        new, weights = adaptive_frequency(history, picks)
        neutral += weights[0] == 1
        forecasts = np.stack([old, new, np.full_like(new, picks / len(new))])
        losses.append(((forecasts - data[t]) ** 2).mean(axis=1))
    print("old / adaptive / uniform Brier", np.mean(losses, axis=0), "neutral", neutral)


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "resources/dlt_history.csv"
    with path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) >= 270 and all(a["issue"] < b["issue"] for a, b in zip(rows, rows[1:]))
    print(rows[-200]["issue"], rows[-1]["issue"])
    for key, pool, picks in [("f", 35, 5), ("b", 12, 2)]:
        data = np.zeros((len(rows), pool))
        for i, row in enumerate(rows):
            for j in range(1, picks + 1):
                data[i, int(row[f"{key}{j}"]) - 1] = 1
        compare(data, picks)
