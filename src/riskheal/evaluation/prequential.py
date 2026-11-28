"""Prequential (test-then-train) evaluation of a learner on a stream."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from riskheal.streams.batching import iter_batches


class StreamLearner(Protocol):
    """Anything that can be evaluated on a stream.

    It must be able to predict, and to learn from a batch of labelled data.
    (A learner that never updates simply does nothing in `learn`.)
    """

    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def learn(self, X: np.ndarray, y: np.ndarray) -> None: ...


@dataclass(frozen=True)
class PrequentialResult:
    """What happened, batch by batch.

    batch_starts   : row position where each batch begins
    batch_accuracy : accuracy on each batch (measured BEFORE learning from it)
    n_correct      : total correct predictions
    n_seen         : total predictions made
    """

    batch_starts: np.ndarray
    batch_accuracy: np.ndarray
    n_correct: int
    n_seen: int

    @property
    def overall_accuracy(self) -> float:
        return self.n_correct / self.n_seen


def run_prequential(
    learner: StreamLearner,
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    start: int = 0,
) -> PrequentialResult:
    """Run test-then-train over the stream from row `start` onwards.

    For every batch:
      1. TEST  - the learner predicts the batch
      2. SCORE - compare predictions with the true labels
      3. TRAIN - the learner may learn from the batch
    """
    starts, accuracies = [], []
    n_correct = 0
    n_seen = 0

    for offset, X_batch, y_batch in iter_batches(X[start:], y[start:], batch_size):
        y_pred = learner.predict(X_batch)          # 1. test
        correct = y_pred == y_batch                # 2. score (True/False per row)

        starts.append(start + offset)
        accuracies.append(correct.mean())
        n_correct += int(correct.sum())
        n_seen += len(y_batch)

        learner.learn(X_batch, y_batch)            # 3. train

    return PrequentialResult(
        batch_starts=np.array(starts),
        batch_accuracy=np.array(accuracies),
        n_correct=n_correct,
        n_seen=n_seen,
    )
