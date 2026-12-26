import numpy as np
import pytest

from mdd.evaluation import metrics


def test_perfect_and_inverted_scores() -> None:
    y = [0, 0, 1, 1]
    assert metrics.auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.eer(y, [0.1, 0.2, 0.8, 0.9])[0] == 0.0
    assert metrics.auc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_eer_matches_a_brute_force_search() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    s = rng.normal(loc=y * 1.0, scale=1.0)
    rate, threshold = metrics.eer(y, s)
    best = min((max(np.mean(s[y == 0] >= t), np.mean(s[y == 1] < t)), t) for t in np.sort(s))
    assert rate == pytest.approx(best[0], abs=0.005)
    # At the chosen threshold, the two error rates are close to each other.
    fpr, fnr = np.mean(s[y == 0] >= threshold), np.mean(s[y == 1] < threshold)
    assert abs(fpr - fnr) < 0.01


def test_counts_at_a_threshold() -> None:
    result = metrics.at_threshold([0, 0, 1, 1, 1], [0.2, 0.7, 0.6, 0.8, 0.3], 0.5)
    # Predicted fake: 0.7 (wrong), 0.6 and 0.8 (right). Missed: 0.3.
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["accuracy"] == pytest.approx(3 / 5)
    assert result["false_positive_rate"] == pytest.approx(1 / 2)


def test_bootstrap_interval_contains_the_estimate_and_is_repeatable() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = rng.normal(loc=y * 1.5)
    first = metrics.bootstrap(y, s, threshold=0.75, resamples=100, seed=3)
    assert first == metrics.bootstrap(y, s, threshold=0.75, resamples=100, seed=3)
    for item in first.values():
        assert item["low"] <= item["value"] <= item["high"]
    assert first["auc"]["high"] - first["auc"]["low"] < 0.15


@pytest.mark.parametrize(
    ("labels", "scores"),
    [([0, 1], [0.5]), ([0, 2], [0.1, 0.2]), ([0, 1], [0.1, np.nan])],
    ids=["length", "bad-label", "nan"],
)
def test_bad_inputs_are_refused(labels: list[int], scores: list[float]) -> None:
    with pytest.raises(ValueError):
        metrics.auc(labels, scores)


def test_single_class_is_refused() -> None:
    with pytest.raises(ValueError, match="both"):
        metrics.eer([1, 1], [0.2, 0.3])
