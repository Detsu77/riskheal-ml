# RiskHeal-ML

**A risk-aware self-healing machine learning framework for adaptive learning under concept drift.**

> **Status:** 🚧 Work in progress — Milestone 0 (project setup). No experimental results yet.

## What is this?

Machine learning models are trained on past data. When the world changes, the patterns they learned
can stop being true. This is called **concept drift**, and it slowly (or suddenly) makes a deployed
model less reliable.

Most existing systems react to drift in one fixed way: *drift detected → retrain*. RiskHeal-ML instead:

1. **Monitors** the model with several signals: statistical drift detectors (ADWIN, EDDM),
   prediction uncertainty (entropy) and performance degradation.
2. **Scores the risk** of continuing with the current model.
3. **Chooses a level of healing** — no action, incremental update, replay-assisted update or full
   retraining — while checking that the cost of the action is justified.
4. **Validates before deploying**: an adapted *Challenger* model replaces the current *Champion*
   only if it is clearly better, with rollback if a promoted model later degrades.

ADWIN, EDDM, entropy-based uncertainty, experience replay and champion–challenger validation are
established techniques. The contribution explored here is the **risk-based decision policy that
combines them**.

## Project origin

RiskHeal-ML originated as a team project for *Advances in Machine Learning* (M.Tech Data Science and
Analytics, MIT World Peace University, Pune) by Soham Nandanwar, Aditya Singh, Yash Dhawale and
Omkar Erande. This repository is an independent implementation by **Soham Nandanwar**.

## Setup (Windows, PowerShell)

```powershell
git clone <repo-url>
cd riskheal-ml
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements-lock.txt` lists the exact version of every installed package, for full reproducibility.

## Documentation

- [`docs/PROGRESS.md`](docs/PROGRESS.md) — milestone checklist and current status
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — design decisions and the reasons behind them
