"""M1 Part 3: a static model meets concept drift."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, no pop-up window
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from riskheal.baselines.static import StaticBaseline
from riskheal.evaluation.prequential import run_prequential
from riskheal.streams.synthetic import make_sea_stream

THRESHOLDS = [8, 9, 7, 9.5]
SEGMENT_LENGTH = 2000
NOISE = 0.10
WARMUP = 1000        # rows used for initial training (not evaluated)
BATCH_SIZE = 200
SEED = 42

# 1. Create the stream.
stream = make_sea_stream(THRESHOLDS, SEGMENT_LENGTH, noise=NOISE, seed=SEED)

# 2. Train the static model once on the first WARMUP rows.
learner = StaticBaseline(LogisticRegression())
learner.fit_initial(stream.X[:WARMUP], stream.y[:WARMUP])

# 3. Test-then-train over the rest of the stream.
result = run_prequential(learner, stream.X, stream.y, BATCH_SIZE, start=WARMUP)

# 4. Report.
print(f"Overall prequential accuracy: {result.overall_accuracy:.3f}")
print("Mean batch accuracy per segment:")
for seg, theta in enumerate(THRESHOLDS):
    lo, hi = seg * SEGMENT_LENGTH, (seg + 1) * SEGMENT_LENGTH
    in_seg = (result.batch_starts >= lo) & (result.batch_starts < hi)
    print(f"  segment {seg} (theta={theta}): {result.batch_accuracy[in_seg].mean():.3f}")

# 5. Plot accuracy per batch, with the true drift points marked.
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(result.batch_starts, result.batch_accuracy, marker="o", label="Static model")
ax.axhline(1 - NOISE, color="grey", linestyle=":", label="Best possible (1 - noise)")
for i, point in enumerate(stream.drift_points):
    ax.axvline(point, color="red", linestyle="--", label="True drift" if i == 0 else None)
ax.set_xlabel("Position in stream (row)")
ax.set_ylabel("Accuracy on batch")
ax.set_ylim(0.5, 1.0)
ax.set_title("SEA stream: a static model meets concept drift")
ax.legend(loc="lower left")
fig.tight_layout()

out = Path("results/figures/m1_static_sea.png")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=120)
print(f"\nChart saved to {out}")
