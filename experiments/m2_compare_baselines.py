"""M2: static vs always-learn on the same SEA stream."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from riskheal.baselines.periodic import PeriodicBaseline
from riskheal.baselines.incremental import IncrementalBaseline
from riskheal.baselines.static import StaticBaseline
from riskheal.evaluation.prequential import run_prequential
from riskheal.streams.synthetic import make_sea_stream

WARMUP = 1000
stream = make_sea_stream([8, 9, 7, 9.5], 2000, noise=0.10, seed=42)

learners = {
    "Static": StaticBaseline(LogisticRegression()),
    "Always-Learn": IncrementalBaseline(),
    "Periodic": PeriodicBaseline(),
    "Periodic (2, 400)": PeriodicBaseline(every=2, window=400),
}

fig, ax = plt.subplots(figsize=(10, 4))

for name, learner in learners.items():
    learner.fit_initial(stream.X[:WARMUP], stream.y[:WARMUP])
    result = run_prequential(learner, stream.X, stream.y, 200, start=WARMUP)
    print(f"{name}: {result.overall_accuracy:.3f}")
    ax.plot(result.batch_starts, result.batch_accuracy, marker="o", label=name)

for point in stream.drift_points:
    ax.axvline(point, color="red", linestyle="--")

ax.set_xlabel("Position in stream (row)")
ax.set_ylabel("Batch accuracy")
ax.set_ylim(0.5, 1.0)
ax.set_title("Comparison of baselines on a drifting SEA stream")
ax.legend(loc="lower left")
fig.tight_layout()

out = Path("results/figures/m2_baselines2.png")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=120)
print(f"Chart saved to {out}")