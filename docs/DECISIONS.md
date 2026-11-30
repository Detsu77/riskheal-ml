# Design Decisions

Every important choice is recorded here with the reason for it, so the project can always be
explained and nothing changes silently. Newest decisions go at the bottom.

Format: **What** we decided · **Why** · **Alternatives** we considered.

---

## D-001 · The IJERT paper is not used (2026-11-27)
- **What:** The project report is the methodology reference. The research paper and all its numbers
  are not used, cited or reproduced.
- **Why:** The paper's results were placeholders, not real experiments. All results in this project
  come from our own experiments.
- **Note:** The paper is being withdrawn from IJERT.

## D-002 · Adaptation cost is handled separately from risk ("Option B") (2026-11-27)
- **What:** The risk score uses only three signals about the model's state:
  `R_t = α·D_drift + β·U_t + γ·D_perf`. Cost is used afterwards, when choosing the action: a tier
  is only used if its measured cost is justified by the risk; otherwise a cheaper tier is chosen.
- **Why:** In the report's formula `R_t = αD + βU + γP + δC`, a *higher* cost increases risk, which
  pushes the system towards *more expensive* actions — the opposite of what is intended. Also, cost
  belongs to an action, so it cannot be known before the action is chosen.
- **Alternatives:** (A) keep the original formula and document the issue; (C) use cost as a hard
  budget limit.
- **Deviation from report:** Yes (§7.4). Details are designed in M6.

## D-003 · Drift detectors per instance, decisions per batch (2026-11-27)
- **What:** ADWIN and EDDM see every single observation. Risk and healing decisions happen once per
  batch. Batch size is a config setting (starting value: 200 for SEA).
- **Why:** The detectors are designed for one-at-a-time input. Retraining after every observation
  would be wasteful.

## D-004 · Risk is computed every batch (2026-11-27)
- **What:** Main design: compute `R_t` every batch. The report's gated version (compute risk only
  after a detector fires, Fig. 6.2) is kept as an experiment to compare against.
- **Why:** A gate would ignore slow degradation that the detectors miss. A low score already leads
  to "no adaptation", so the gate adds nothing.

## D-005 · Labels available immediately first; delayed labels later (2026-11-27)
- **What:** Start with labels arriving right after prediction. The code allows a label delay from
  the beginning; delayed-label experiments come later.
- **Why:** Get the core working before adding a harder, more realistic condition.

## D-006 · Six datasets (2026-11-27)
- **What:** SEA, Rotating Hyperplane, ELEC2, INSECTS, Gas Sensor Array Drift, Airlines. Introduced
  one at a time, synthetic first.
- **Why:** RE2-OB (graph-structured microservice telemetry) and OpsEval (question-answering
  benchmark) are not stream-classification tasks.
- **Deviation from report:** Yes (§6.2 lists 8 datasets; Fig. 6.1 lists these 6).

## D-007 · Rollback means "undo a promotion" (2026-11-27)
- **What:** Rollback restores the previous Champion when a *promoted* model degrades after
  deployment (report §6.4).
- **Why:** The report's figures place rollback after a *rejected* Challenger, where the Champion
  never changed, so there would be nothing to roll back.

## D-008 · Environment (2026-11-27)
- **What:** Windows 11, Python 3.14.3, a project virtual environment (`.venv`), project at
  `D:\Projects\riskheal-ml`. Solo repository.
- **Why:** River 0.27.0 provides a Python 3.14 Windows wheel; all core libraries installed and
  imported successfully.

## D-009 · SEA label rule follows River: label 1 if f1 + f2 > θ (2026-11-28)
- **What:** Use River's convention for SEA labels.
- **Why:** Descriptions of SEA disagree on the direction of the rule. Following the library we
  compare against keeps our data consistent with it (checked in River 0.27.0 source).

## D-010 · Our own NumPy SEA generator instead of River's (2026-11-28)
- **What:** `make_sea_stream` in `src/riskheal/streams/synthetic.py`.
- **Why:** Produces whole arrays at once (fast), lets us choose any θ schedule, and records
  the true drift points. Same rule as River's SEA (D-009).
- **Not yet:** gradual drift. Added when needed.

## D-011 · How code gets written: a mix that shifts towards me (2026-11-28)
- **What:** Complex/new code: Claude explains and shows it in small pieces, I type it.
  Small pieces using ideas I already know: I write first, Claude reviews.
  Zips only for setup files. Over time I write more; by M10 I write most code.
- **Why:** Reading code feels like understanding but isn't. Writing it is what lets me
  explain and debug it myself.

## D-012 · Base learner: SGDClassifier with scaling (2026-12-01)
- **What:** `SGDClassifier(loss="log_loss", learning_rate="constant", eta0=0.01)`,
  with `StandardScaler` fit on the warm-up data only.
- **Why:** Supports both nudging (`partial_fit`) and predicting probabilities, which
  we need for uncertainty in M4. The default step size made the model jump wildly
  on SEA; a small constant step was steady. Scaler fit on warm-up only, so no
  future data is used.
- **Revisit:** step size is a starting value, to be tuned in M12.