# RiskHeal-ML — Progress

> **Teaching rule:** All explanations, answers and lessons must use simple words a complete beginner
> can understand: define every new term, examples before formulas, everyday analogies, no
> unexplained jargon.
> **Coding rule:** see D-011. I type or write the code myself; zips only for setup files.
>
> **To continue in a new conversation:** share this file, `DECISIONS.md` and the project report.

Last updated: 2026-12-04

## Current status

- **Current milestone:** M3 — Performance monitor
- **Next up:** M4 — Uncertainty (entropy)

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 |
| Python | 3.14.3 |
| Project folder | `D:\Projects\riskheal-ml` |
| Virtual environment | `.venv` (activate: `.\.venv\Scripts\Activate.ps1`) |
| Git | 2.56.1 |
| GitHub | https://github.com/Detsu77/riskheal-ml |

Key library versions: numpy 2.5.5 · pandas 3.1.1 · scikit-learn 1.9.1 · river 0.27.0 ·
scipy 1.18.1 · matplotlib 3.11.2 · pyyaml 6.0.4 · pytest 9.2.0

## Milestone checklist

**Phase 1–2: Plan and design**
- [x] Read project report, identify components, issues and datasets
- [x] Architecture, roadmap and folder structure agreed
- [x] Initial design decisions recorded (D-001 to D-008)

**Phase 3: Components**
- [x] M0 — Setup: Git, virtual environment, libraries, docs, first commit
- [x] M1 — Streams and prequential (test-then-train) evaluation, static baseline
- [x] M2 — Base learner wrapper; incremental and periodic baselines
- [ ] M3 — Performance monitor (rolling metrics, reference performance, label-delay hook)
- [ ] M4 — Uncertainty (entropy)
- [ ] M5 — Drift detectors (EDDM from scratch, then River ADWIN/EDDM); drift-triggered baseline
- [ ] M6 — Risk engine and tier policy (incl. cost handling, D-002)
- [ ] M7 — Replay buffer; catastrophic forgetting demo
- [ ] M8 — Four healing strategies
- [ ] M9 — Champion–Challenger, checkpoints, rollback

**Phase 4: Integration**
- [ ] M10 — Pipeline orchestrator and decision log

**Phase 5: Experiments**
- [ ] M11 — Experiment runner (configs, seeds, metrics, plots)
- [ ] M12 — Calibrate weights/thresholds on development streams; sensitivity analysis
- [ ] M13 — Real datasets: ELEC2 → INSECTS → Gas Sensor → Airlines
- [ ] M14 — Baselines (incl. Adaptive Random Forest), ablations, significance tests

**Phase 6: Improve and present**
- [ ] M15 — Improvements, README, diagrams, demo, CV and LinkedIn material

## Concepts learned

- Overall RiskHeal-ML architecture and the closed loop
- Git basics: repository, commit, GitHub
- Virtual environments and why each project gets its own
- pip, installing libraries, recording versions for reproducibility
- Git workflow: staging area (add), commit, remote, push
- Debugging a failed push: read the error, list causes, check each with evidence
- Batch vs streaming learning; types of drift (sudden, gradual, incremental, recurring)
- Test-then-train (prequential) evaluation, built step by step
- SEA stream: the rule, label noise, why only rows near the boundary change
- Batch-to-batch wobble: why drift is hard to tell apart from bad luck
- Python: NumPy arrays, columns, comparisons, mean, for loops, range, slicing, if, def
- Testing with pytest: assert, passing and failing tests
- How real models store rules: weights and bias
- Learning by nudging (partial_fit) vs starting over (fit); SGD and step size
- Scaling inputs; fit the scaler on warm-up data only
- Three baselines: static, always-learn, periodic, and their trade-offs
- A model tuned to the present can be hit harder by the next drift
- Python: classes, self, methods, dictionaries, f-strings, np.concatenate, negative slicing
- Testing: fake learners, testing tricky lines, breaking code to check a test catches it

## Open questions (decided when we reach them)

- Replay buffer strategy: reservoir vs class-balanced sampling (M7)
- Promotion rule: validation window size, margin ε, statistical test, retention check (M9)
- What to do when healing keeps failing batch after batch (M9)
- Tuning protocol for weights/thresholds (M12)
- Choose a license for the repository (before M15)
- Tune baseline settings fairly (e.g. Periodic's `every` and `window`), the same way as RiskHeal-ML's (M12)

## Known issues / bugs

- None yet.
