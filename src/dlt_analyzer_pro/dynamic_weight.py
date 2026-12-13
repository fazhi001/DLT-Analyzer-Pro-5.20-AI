from __future__ import annotations

from datetime import datetime

import numpy as np

from .ai_engine import _weighted_ensemble
from .ai_features import recent_five_years
from .ai_models import component_scores
from .ai_types import (
    COMPONENT_LABELS,
    COMPONENT_NAMES,
    DEFAULT_WEIGHTS,
    DynamicWeightResult,
    ModelPerformance,
)
from .baseline_guard import blend_with_uniform, fit_baseline_guard
from .models import Draw


_ML_COMPONENTS = frozenset({"xgboost", "lightgbm"})
_MIN_SELECTION_PERIODS = 10
_MIN_GUARD_PERIODS = 10


def _component_names(include_ml: bool) -> tuple[str, ...]:
    """Return only components that are actually evaluated."""
    if include_ml:
        return COMPONENT_NAMES
    return tuple(name for name in COMPONENT_NAMES if name not in _ML_COMPONENTS)


def _probability(values: np.ndarray) -> np.ndarray:
    output = np.maximum(np.asarray(values, dtype=float), 1e-9)
    output /= output.sum()
    return output


def _target(draw: Draw, zone: str) -> np.ndarray:
    pool = 35 if zone == "front" else 12
    output = np.zeros(pool, dtype=float)
    numbers = draw.front if zone == "front" else draw.back
    output[np.asarray(numbers, dtype=int) - 1] = 1.0
    return output


def _hits(probability: np.ndarray, actual: tuple[int, ...], picks: int) -> int:
    indices = np.argpartition(probability, -picks)[-picks:]
    predicted = {int(index) + 1 for index in indices}
    return len(predicted & set(actual))


def _brier(probability: np.ndarray, target: np.ndarray, picks: int) -> float:
    return float(np.mean((probability * picks - target) ** 2))


def _normalize_quality(values: np.ndarray, inverse: bool = False) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-12:
        return np.full(values.shape, 0.5, dtype=float)
    normalized = (values - low) / (high - low)
    return 1.0 - normalized if inverse else normalized


def _bounded_weights(raw: np.ndarray, floor: float = 0.025, ceiling: float = 0.50) -> np.ndarray:
    weights = np.asarray(raw, dtype=float)
    weights = np.maximum(weights, 1e-12)
    weights /= weights.sum()
    for _ in range(12):
        weights = np.clip(weights, floor, ceiling)
        weights /= weights.sum()
    return weights


def _current_vector(
    current_weights: dict[str, float] | None,
    component_names: tuple[str, ...] = COMPONENT_NAMES,
) -> np.ndarray:
    current = current_weights or DEFAULT_WEIGHTS
    vector = np.asarray(
        [max(0.0, float(current.get(name, 0.0))) for name in component_names],
        dtype=float,
    )
    if vector.sum() <= 0:
        vector = np.asarray(
            [DEFAULT_WEIGHTS[name] for name in component_names],
            dtype=float,
        )
    vector /= vector.sum()
    return vector


def _recency_weights(size: int, decay: float) -> np.ndarray:
    """Normalized chronological weights; newest out-of-sample fold gets most weight."""
    count = max(1, int(size))
    factor = float(np.clip(decay, 0.80, 1.0))
    values = factor ** np.arange(count - 1, -1, -1, dtype=float)
    return values / values.sum()


def _weighted_average(values: list[float], weights: np.ndarray) -> float:
    data = np.asarray(values, dtype=float)
    if len(data) != len(weights):
        raise ValueError("metrics and recency weights must be aligned")
    return float(np.dot(data, weights))


def _ensemble_uncertainty(
    folds: list[dict[str, np.ndarray]],
    weights: dict[str, float],
    recent_folds: int = 10,
) -> float:
    """Average component disagreement in total-variation distance (0=agreement)."""
    sample = folds[-max(1, int(recent_folds)):]
    distances: list[float] = []
    for components in sample:
        ensemble = _weighted_ensemble(components, weights)
        component_distance = [
            0.5 * float(np.abs(probability - ensemble).sum())
            for probability in components.values()
        ]
        distances.append(float(np.mean(component_distance)))
    return float(np.clip(np.mean(distances) if distances else 1.0, 0.0, 1.0))


def _uncertainty_guarded_share(
    share: float,
    uncertainty: float,
    probabilities: list[np.ndarray],
    targets: list[np.ndarray],
    picks: int,
) -> float:
    """Shrink model influence when components disagree, never keeping a worse-than-baseline blend."""
    proposed = float(np.clip(share * max(0.25, 1.0 - uncertainty), 0.0, 1.0))
    if not probabilities:
        return 0.0
    protected = [_brier(blend_with_uniform(item, proposed), target, picks) for item, target in zip(probabilities, targets, strict=True)]
    baseline = [_brier(np.full(item.size, 1.0 / item.size), target, picks) for item, target in zip(probabilities, targets, strict=True)]
    return proposed if float(np.mean(protected)) <= float(np.mean(baseline)) + 1e-12 else 0.0


def _safe_fallback_result(
    current_weights: dict[str, float] | None,
    include_ml: bool,
    reason: str,
) -> DynamicWeightResult:
    """Return a deploy-safe baseline result when evaluation cannot be split."""
    component_names = _component_names(include_ml)
    current = _current_vector(current_weights, component_names)
    weights = {
        name: float(current[index])
        for index, name in enumerate(component_names)
    }
    return DynamicWeightResult(
        periods=0,
        weights=weights,
        rankings=(),
        confidence=0.0,
        generated_at=datetime.now().isoformat(timespec="seconds"),
        front_weights=dict(weights),
        back_weights=dict(weights),
        front_model_share=0.0,
        back_model_share=0.0,
        front_bss=0.0,
        back_bss=0.0,
        front_bss_ci_lower=0.0,
        front_bss_ci_upper=0.0,
        back_bss_ci_lower=0.0,
        back_bss_ci_upper=0.0,
        guard_notes=(reason,),
        front_uncertainty=1.0,
        back_uncertainty=1.0,
    )


def _zone_weight_vector(
    rows: list[dict[str, float]],
    zone: str,
    current: np.ndarray,
    learning_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    losses = np.asarray([row[f"{zone}_brier"] for row in rows], dtype=float)
    picks = 5.0 if zone == "front" else 2.0
    hit_rates = np.asarray([row[f"{zone}_hits"] / picks for row in rows], dtype=float)

    # Primary objective is strictly proper probability quality. Hit rate only breaks
    # near-ties and cannot dominate the Brier loss.
    loss_quality = _normalize_quality(losses, inverse=True)
    hit_quality = _normalize_quality(hit_rates)
    quality = 0.90 * loss_quality + 0.10 * hit_quality

    temperature = 2.0
    target_raw = np.exp(temperature * (quality - quality.max()))
    target = _bounded_weights(target_raw)
    rate = min(0.60, max(0.05, float(learning_rate)))
    final = _bounded_weights((1.0 - rate) * current + rate * target)
    return quality, target, final


def tune_weights(folds, targets, names, picks):
    """Choose team size on chronological one-step losses within selection only."""
    def rank(end):
        return sorted(names, key=lambda name: np.mean([
            _brier(fold[name], truth, picks)
            for fold, truth in zip(folds[:end], targets[:end])
        ]))

    # Compare sparse teams with a uniform forecast. Ties favor uniform.
    errors = np.zeros(len(names) + 1)
    uniform = np.full_like(targets[0], 1 / len(targets[0]), dtype=float)
    for t in range(len(folds) // 2, len(folds)):
        errors[0] += _brier(uniform, targets[t], picks)
        total = np.zeros_like(uniform)
        for k, name in enumerate(rank(t), 1):
            total += folds[t][name]
            errors[k] += _brier(total / k, targets[t], picks)
    size = int(np.argmin(errors))
    winners = rank(len(folds))[:size]
    # A zero-sized team keeps a diagnostic ranking but gets zero deployed share.
    if not winners:
        winners = list(names)
    return np.array([float(name in winners) / len(winners) for name in names]), size


def evaluate_dynamic_weights(
    draws: list[Draw],
    periods: int = 30,
    current_weights: dict[str, float] | None = None,
    learning_rate: float = 0.20,
    estimators: int = 140,
    include_ml: bool = True,
    calibrate: bool = True,
    recency_decay: float = 0.97,
    seed: int = 20260721,
    progress=None,
    compete: bool = False,
) -> DynamicWeightResult:
    """Rank components by rolling OOS Brier and apply a uniform-baseline guard."""
    selected = recent_five_years(draws)
    component_names = _component_names(include_ml)
    if len(selected) < 100:
        return _safe_fallback_result(
            current_weights,
            include_ml,
            "历史数据不足100期，无法形成独立选权集和留出保护集；已安全回退均匀基线。",
        )

    # 4.2.2 silently clipped this value to 20. The guard version accepts a real
    # 30/50/100-period window, constrained only by available history.
    periods = max(3, min(int(periods), 100, len(selected) - 80))
    start = len(selected) - periods
    metrics = {
        name: {"front_brier": [], "back_brier": [], "front_hits": [], "back_hits": []}
        for name in component_names
    }
    front_folds: list[dict[str, np.ndarray]] = []
    back_folds: list[dict[str, np.ndarray]] = []
    front_targets: list[np.ndarray] = []
    back_targets: list[np.ndarray] = []

    for offset, index in enumerate(range(start, len(selected))):
        training = selected[:index]
        actual = selected[index]
        front_components, _ = component_scores(
            training,
            "front",
            estimators=estimators if compete else max(30, min(int(estimators), 120) // 2),
            random_state=seed + (0 if compete else index),
            include_ml=include_ml,
            fast_ml=not compete,
            calibrate=calibrate,
        )
        back_components, _ = component_scores(
            training,
            "back",
            estimators=estimators if compete else max(30, min(int(estimators), 120) // 2),
            random_state=seed + (0 if compete else index) + 1,
            include_ml=include_ml,
            fast_ml=not compete,
            calibrate=calibrate,
        )
        front_components = {
            name: _probability(front_components[name])
            for name in component_names
        }
        back_components = {
            name: _probability(back_components[name])
            for name in component_names
        }
        target_front = _target(actual, "front")
        target_back = _target(actual, "back")

        front_folds.append(front_components)
        back_folds.append(back_components)
        front_targets.append(target_front)
        back_targets.append(target_back)

        for name in component_names:
            front_probability = front_components[name]
            back_probability = back_components[name]
            metrics[name]["front_brier"].append(_brier(front_probability, target_front, 5))
            metrics[name]["back_brier"].append(_brier(back_probability, target_back, 2))
            metrics[name]["front_hits"].append(_hits(front_probability, actual.front, 5))
            metrics[name]["back_hits"].append(_hits(back_probability, actual.back, 2))
        if progress is not None:
            progress(f"滚动评估模型 {offset + 1}/{periods}", 0.72 * (offset + 1) / periods)

    # Weight selection and baseline protection must never inspect the same folds.
    # Small windows remain useful as diagnostics, but cannot enable a model.
    minimum_independent_periods = _MIN_SELECTION_PERIODS + _MIN_GUARD_PERIODS
    has_independent_guard = periods >= minimum_independent_periods
    if not has_independent_guard:
        selection_count = periods
        guard_start = periods
        guard_periods = 0
    else:
        holdout_count = min(
            30,
            max(_MIN_GUARD_PERIODS, periods // 3),
            periods - _MIN_SELECTION_PERIODS,
        )
        selection_count = periods - holdout_count
        guard_start = selection_count
        guard_periods = holdout_count

    rows: list[dict[str, float | str]] = []
    selection_weights = _recency_weights(selection_count, recency_decay)
    for name in component_names:
        rows.append(
            {
                "name": name,
                "front_brier": _weighted_average(metrics[name]["front_brier"][:selection_count], selection_weights),
                "back_brier": _weighted_average(metrics[name]["back_brier"][:selection_count], selection_weights),
                "front_hits": _weighted_average(metrics[name]["front_hits"][:selection_count], selection_weights),
                "back_hits": _weighted_average(metrics[name]["back_hits"][:selection_count], selection_weights),
            }
        )

    current = _current_vector(current_weights, component_names)
    front_quality, front_target, front_final = _zone_weight_vector(rows, "front", current, learning_rate)
    back_quality, back_target, back_final = _zone_weight_vector(rows, "back", current, learning_rate)

    # Without an independent guard, report diagnostics but do not deploy newly
    # selected weights or any non-zero model share.
    if not has_independent_guard:
        front_final = current.copy()
        back_final = current.copy()

    if compete and has_independent_guard:
        front_final, front_size = tune_weights(
            front_folds[:selection_count], front_targets[:selection_count], component_names, 5
        )
        back_final, back_size = tune_weights(
            back_folds[:selection_count], back_targets[:selection_count], component_names, 2
        )

    front_weights = {
        name: float(front_final[index])
        for index, name in enumerate(component_names)
    }
    back_weights = {
        name: float(back_final[index])
        for index, name in enumerate(component_names)
    }

    front_probabilities = [_weighted_ensemble(fold, front_weights) for fold in front_folds]
    back_probabilities = [_weighted_ensemble(fold, back_weights) for fold in back_folds]
    front_uncertainty = _ensemble_uncertainty(front_folds[:selection_count], front_weights)
    back_uncertainty = _ensemble_uncertainty(back_folds[:selection_count], back_weights)
    if has_independent_guard:
        if progress is not None:
            progress("计算前后区基线保护", 0.82)
        front_guard = fit_baseline_guard(
            front_probabilities[guard_start:],
            front_targets[guard_start:],
            picks=5,
            bootstrap_samples=max(1000, min(5000, guard_periods * 100)),
            seed=seed + 81_001,
        )
        back_guard = fit_baseline_guard(
            back_probabilities[guard_start:],
            back_targets[guard_start:],
            picks=2,
            bootstrap_samples=max(1000, min(5000, guard_periods * 100)),
            seed=seed + 81_002,
        )
        front_share = _uncertainty_guarded_share(
            front_guard.model_share,
            front_uncertainty,
            front_probabilities[guard_start:],
            front_targets[guard_start:],
            5,
        )
        back_share = _uncertainty_guarded_share(
            back_guard.model_share,
            back_uncertainty,
            back_probabilities[guard_start:],
            back_targets[guard_start:],
            2,
        )
        if compete:
            if not front_size:
                front_share = 0.0
            if not back_size:
                back_share = 0.0
        front_bss = front_guard.raw_bss
        back_bss = back_guard.raw_bss
        front_bss_interval = (front_guard.bss_ci_lower, front_guard.bss_ci_upper)
        back_bss_interval = (back_guard.bss_ci_lower, back_guard.bss_ci_upper)
        guard_notes = (front_guard.reason, back_guard.reason)
    else:
        front_share = 0.0
        back_share = 0.0
        front_bss = 0.0
        back_bss = 0.0
        front_bss_interval = (0.0, 0.0)
        back_bss_interval = (0.0, 0.0)
        guard_notes = (
            f"仅有{periods}期滚动样本，至少需要{minimum_independent_periods}期"
            "才能独立选权和留出保护；AI份额已设为0。",
        )

    # Preserve the legacy front/back weighted summary, using only components that
    # were actually evaluated.
    combined_final = (5.0 / 7.0) * front_final + (2.0 / 7.0) * back_final
    combined_final /= combined_final.sum()
    combined_target = (5.0 / 7.0) * front_target + (2.0 / 7.0) * back_target
    combined_target /= combined_target.sum()
    combined_quality = (5.0 / 7.0) * front_quality + (2.0 / 7.0) * back_quality

    performances = []
    for index, row in enumerate(rows):
        performances.append(
            ModelPerformance(
                model_name=str(row["name"]),
                label=COMPONENT_LABELS[str(row["name"])],
                front_brier=float(row["front_brier"]),
                back_brier=float(row["back_brier"]),
                front_hits=float(row["front_hits"]),
                back_hits=float(row["back_hits"]),
                quality_score=float(100.0 * combined_quality[index]),
                target_weight=float(combined_target[index]),
                final_weight=float(combined_final[index]),
                trend=float(combined_final[index] - current[index]),
            )
        )
    performances.sort(key=lambda item: (item.final_weight, item.quality_score), reverse=True)
    if progress is not None:
        progress("动态权重与基线保护完成", 1.0)

    return DynamicWeightResult(
        periods=periods,
        weights={
            name: float(combined_final[index])
            for index, name in enumerate(component_names)
        },
        rankings=tuple(performances),
        confidence=(
            float(1.0 - np.exp(-guard_periods / 20.0))
            if has_independent_guard
            else 0.0
        ),
        generated_at=datetime.now().isoformat(timespec="seconds"),
        front_weights=front_weights,
        back_weights=back_weights,
        front_model_share=front_share,
        back_model_share=back_share,
        front_bss=front_bss,
        back_bss=back_bss,
        front_bss_ci_lower=front_bss_interval[0],
        front_bss_ci_upper=front_bss_interval[1],
        back_bss_ci_lower=back_bss_interval[0],
        back_bss_ci_upper=back_bss_interval[1],
        guard_notes=guard_notes + (
            f"模型分歧：前区{front_uncertainty:.1%}，后区{back_uncertainty:.1%}；已据此收缩AI权重。",
        ),
        front_uncertainty=front_uncertainty,
        back_uncertainty=back_uncertainty,
    )
