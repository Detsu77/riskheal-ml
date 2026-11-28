"""Synthetic data streams with concept drift at positions we choose.

Because we decide exactly when the world changes, we can later check
whether (and how quickly) RiskHeal-ML notices and recovers.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StreamData:
    """A complete synthetic stream, kept in time order.

    X            : inputs, one row per observation, shape (n_samples, n_features)
    y            : correct answers (0 or 1), shape (n_samples,)
    concept      : which segment (rule) each row came from, shape (n_samples,)
    drift_points : row positions where a new rule starts
    """

    X: np.ndarray
    y: np.ndarray
    concept: np.ndarray
    drift_points: list[int]


def make_sea_stream(
    thresholds: list[float],
    segment_length: int,
    noise: float = 0.10,
    seed: int = 42,
) -> StreamData:
    """Create a SEA stream with sudden drift between segments.

    Rule for each row: label = 1 if f1 + f2 > theta, else 0.
    f3 is random noise and never affects the label.
    Each segment uses its own theta; changing theta creates sudden drift.

    Example: thresholds=[8, 9, 7], segment_length=1000 gives 3000 rows,
    with drift at rows 1000 and 2000.
    """
    if len(thresholds) == 0:
        raise ValueError("thresholds must contain at least one value")
    if segment_length <= 0:
        raise ValueError("segment_length must be positive")
    if not 0.0 <= noise < 0.5:
        raise ValueError("noise must be in [0, 0.5)")

    rng = np.random.default_rng(seed)
    n_segments = len(thresholds)
    n_samples = n_segments * segment_length

    # 1. Inputs: three numbers per row, each uniformly random between 0 and 10.
    X = rng.uniform(0.0, 10.0, size=(n_samples, 3))

    # 2. Which segment each row belongs to: [0,0,...,1,1,...,2,2,...]
    concept = np.repeat(np.arange(n_segments), segment_length)

    # 3. The theta in force for each row, then the correct label.
    theta = np.asarray(thresholds, dtype=float)[concept]
    y = (X[:, 0] + X[:, 1] > theta).astype(int)

    # 4. Label noise: flip a random fraction of labels (imitates data mistakes).
    flip = rng.random(n_samples) < noise
    y[flip] = 1 - y[flip]

    # 5. Record where the rule actually changes (skip if theta repeats).
    drift_points = [
        i * segment_length
        for i in range(1, n_segments)
        if thresholds[i] != thresholds[i - 1]
    ]

    return StreamData(X=X, y=y, concept=concept, drift_points=drift_points)
