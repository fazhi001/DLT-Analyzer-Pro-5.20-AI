"""Persist only the latest evaluation, keyed by all draws and training options."""
import json
from dataclasses import asdict, replace
from tempfile import NamedTemporaryFile

from . import __version__
from .ai_types import DynamicWeightResult, ModelPerformance
from .dynamic_weight import evaluate_dynamic_weights
from .paths import ensure_app_dirs
from .stability import dataset_fingerprint


def evaluate(draws, config, directory=None, refresh=False):
    path = ensure_app_dirs(directory) / "competition.json"
    options = dict(periods=max(20, min(config.dynamic_periods, 100)),
                   estimators=config.ml_estimators, seed=config.seed,
                   calibrate=config.probability_calibration, compete=True,
                   current_weights=dict(config.weights), recency_decay=config.recency_decay)
    key = [__version__, dataset_fingerprint(draws), options]
    if not refresh:
        try:
            data = json.loads(path.read_text(encoding="utf8"))
            if data["key"] == key:
                raw = data["result"]
                raw["rankings"] = tuple(ModelPerformance(**row) for row in raw["rankings"])
                raw["guard_notes"] = tuple(raw["guard_notes"])
                return DynamicWeightResult(**raw)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    result = evaluate_dynamic_weights(draws, **options)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf8") as out:
        json.dump(dict(key=key, result=asdict(result)), out, ensure_ascii=False)
    from pathlib import Path
    Path(out.name).replace(path)
    return result


def deploy(config, result):
    return replace(config, front_weights=result.front_weights, back_weights=result.back_weights,
                   front_model_share=result.front_model_share, back_model_share=result.back_model_share,
                   model_cache=False, normalize_components=True)
