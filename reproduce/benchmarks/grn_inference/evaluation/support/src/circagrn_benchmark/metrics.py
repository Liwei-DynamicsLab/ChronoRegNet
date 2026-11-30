from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def _binary(labels: Sequence[bool | int]) -> list[int]:
    if any(value not in (0, 1) for value in labels):
        raise ValueError("labels must be binary")
    return [int(value) for value in labels]


def _finite(values: Sequence[float]) -> list[float]:
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError("scores must be finite")
    return result


def _score_groups(
    labels: Sequence[bool | int], scores: Sequence[float]
) -> list[tuple[float, int, int]]:
    y = _binary(labels)
    s = _finite(scores)
    if len(y) != len(s) or not y:
        raise ValueError("labels and scores must have the same non-zero length")
    ordered = sorted(zip(s, y), key=lambda item: item[0], reverse=True)
    groups: list[tuple[float, int, int]] = []
    for score, label in ordered:
        if groups and score == groups[-1][0]:
            old_score, positives, total = groups[-1]
            groups[-1] = (old_score, positives + label, total + 1)
        else:
            groups.append((score, label, 1))
    return groups


def average_precision(
    labels: Sequence[bool | int], scores: Sequence[float]
) -> float:
    groups = _score_groups(labels, scores)
    positives = sum(group[1] for group in groups)
    if positives == 0:
        return math.nan
    true_positive = 0
    retrieved = 0
    previous_recall = 0.0
    value = 0.0
    for _, group_positive, group_total in groups:
        true_positive += group_positive
        retrieved += group_total
        recall = true_positive / positives
        precision = true_positive / retrieved
        value += (recall - previous_recall) * precision
        previous_recall = recall
    return value


def roc_auc(labels: Sequence[bool | int], scores: Sequence[float]) -> float:
    groups = list(reversed(_score_groups(labels, scores)))
    positives = sum(group[1] for group in groups)
    total = sum(group[2] for group in groups)
    negatives = total - positives
    if positives == 0 or negatives == 0:
        return math.nan
    lower_negatives = 0
    concordant = 0.0
    for _, group_positive, group_total in groups:
        group_negative = group_total - group_positive
        concordant += group_positive * lower_negatives
        concordant += 0.5 * group_positive * group_negative
        lower_negatives += group_negative
    return concordant / (positives * negatives)


def expected_precision_enrichment(
    labels: Sequence[bool | int], scores: Sequence[float]
) -> dict[str, float | int]:
    groups = _score_groups(labels, scores)
    positives = sum(group[1] for group in groups)
    total = sum(group[2] for group in groups)
    if positives == 0:
        return {
            "k": 0,
            "expected_tp": math.nan,
            "min_tp": 0,
            "max_tp": 0,
            "epr": math.nan,
        }
    k = positives
    above_positive = 0
    above_total = 0
    expected_tp = 0.0
    min_tp = 0
    max_tp = 0
    for _, group_positive, group_total in groups:
        if above_total + group_total < k:
            above_positive += group_positive
            above_total += group_total
            continue
        if above_total + group_total == k:
            expected_tp = float(above_positive + group_positive)
            min_tp = above_positive + group_positive
            max_tp = min_tp
            break
        remaining = k - above_total
        group_negative = group_total - group_positive
        expected_tp = above_positive + remaining * group_positive / group_total
        min_tp = above_positive + max(0, remaining - group_negative)
        max_tp = above_positive + min(remaining, group_positive)
        break
    random_tp = positives * k / total
    return {
        "k": k,
        "expected_tp": expected_tp,
        "min_tp": min_tp,
        "max_tp": max_tp,
        "epr": expected_tp / random_tp,
    }


def root_mean_square(values: Iterable[float]) -> float:
    data = [float(value) for value in values]
    if not data:
        return math.nan
    return math.sqrt(sum(value * value for value in data) / len(data))


def centered_root_mean_square(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    mean = sum(values) / len(values)
    return root_mean_square(value - mean for value in values)


def signed_nrmse(
    truth: Sequence[float], prediction: Sequence[float]
) -> float:
    if len(truth) != len(prediction) or not truth:
        raise ValueError("truth and prediction must have the same non-zero length")
    error = root_mean_square(
        float(observed) - float(expected)
        for expected, observed in zip(truth, prediction, strict=True)
    )
    denominator = centered_root_mean_square(truth)
    if denominator <= 0:
        raise ValueError("GT dynamic amplitude must be non-zero")
    return error / denominator


def pearson_correlation(
    left: Sequence[float], right: Sequence[float], constant_value: float = 0.0
) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("vectors must have the same non-zero length")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = root_mean_square(left_centered) * root_mean_square(right_centered)
    if denominator <= 0:
        return constant_value
    covariance = sum(
        a * b for a, b in zip(left_centered, right_centered, strict=True)
    ) / len(left)
    return covariance / denominator


def circular_distance_hours(left: float, right: float, period_h: float = 24.0) -> float:
    delta = abs(float(left) - float(right)) % period_h
    return min(delta, period_h - delta)


def median(values: Iterable[float]) -> float:
    data = sorted(float(value) for value in values)
    if not data:
        return math.nan
    middle = len(data) // 2
    if len(data) % 2:
        return data[middle]
    return 0.5 * (data[middle - 1] + data[middle])


def quantile(values: Iterable[float], probability: float) -> float:
    data = sorted(float(value) for value in values)
    if not data:
        return math.nan
    if probability < 0.0 or probability > 1.0:
        raise ValueError("probability must be in [0, 1]")
    position = (len(data) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[lower]
    fraction = position - lower
    return data[lower] * (1.0 - fraction) + data[upper] * fraction


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = 0.5 * (start + 1 + end)
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def spearman_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("vectors must have the same non-zero length")
    return pearson_correlation(_ranks(left), _ranks(right), constant_value=0.0)
