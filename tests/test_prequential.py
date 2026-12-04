import numpy as np

from riskheal.evaluation.prequential import run_prequential


class AlwaysOne:
    """A stand-in learner that always predicts 1, and counts how often it learns."""

    def __init__(self):
        self.learn_calls = 0

    def predict(self, X):
        return np.ones(len(X), dtype=int)

    def learn(self, X, y):
        self.learn_calls += 1


def test_scores_each_batch_correctly():
    """Test that the scores are computed correctly for each batch."""
    X = np.zeros((10, 3))
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    learner = AlwaysOne()

    result = run_prequential(learner, X, y, batch_size=5)

    assert list(result.batch_accuracy) == [1.0, 0.0]
    assert result.overall_accuracy == 0.5
    assert learner.learn_calls == 2


def test_start_skips_warmup_rows():
    """Test that the start parameter skips the warmup rows."""
    X = np.zeros((10, 3))
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    learner = AlwaysOne()

    result = run_prequential(learner, X, y, batch_size=5, start=5)

    assert list(result.batch_starts) == [5]
    assert list(result.batch_accuracy) == [0.0]
    assert result.overall_accuracy == 0.0
    assert learner.learn_calls == 1