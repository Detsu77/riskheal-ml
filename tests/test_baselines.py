import numpy as np

from sklearn.linear_model import LogisticRegression

from riskheal.baselines.periodic import PeriodicBaseline
from riskheal.baselines.static import StaticBaseline
from riskheal.streams.synthetic import make_sea_stream


def test_periodic_remembers_only_window_rows():
    """Test that the periodic baseline only remembers the last `window` rows."""
    stream = make_sea_stream([8], 100)
    learner = PeriodicBaseline(every=5, window=30)

    learner.fit_initial(stream.X[:20], stream.y[:20])
    assert len(learner.X_recent) == 20
    assert len(learner.y_recent) == 20

    learner.learn(stream.X[20:40], stream.y[20:40])
    assert len(learner.X_recent) == 30
    assert len(learner.y_recent) == 30


def test_periodic_retrains_on_schedule():
    """Test that the periodic baseline retrains on schedule."""
    stream = make_sea_stream([8], 100)
    learner = PeriodicBaseline(every=2, window=30)

    learner.fit_initial(stream.X[:20], stream.y[:20])
    learner.learn(stream.X[20:40], stream.y[20:40])
    assert learner.count == 1

    learner.learn(stream.X[40:60], stream.y[40:60])
    assert learner.count == 0  # retrained


def test_static_never_changes():
    """Test that the static baseline never changes after initial fit."""
    stream = make_sea_stream([8], 100)
    learner = StaticBaseline(LogisticRegression())

    learner.fit_initial(stream.X[:20], stream.y[:20])

    before = learner.predict(stream.X[50:100])

    learner.learn(stream.X[20:40], 1 - stream.y[20:40])

    after = learner.predict(stream.X[50:100])
    assert np.array_equal(before, after)