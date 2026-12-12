# RallyChain

Predicting the next shot in elite singles badminton from the rally so far, using
ShuttleSet + ShuttleSet22 (94 matches, 81,939 strokes after deduping).

This first step is the **baselines** for next-shot type: a Markov chain, an HMM and LightGBM on
raw dataset fields only, all with 5-fold cross-validation by match on the 80 development matches.
The 14 locked test matches (`splits/test_matches.csv`) are filtered out at load time and are not
scored here.

![accuracy](results/figures/accuracy.png)

## Results (5-fold CV, 62,209 target strokes)

| Model | Top-1 | 95% CI (by match) | Top-3 | NLL | ECE | Macro-F1 |
|---|---|---|---|---|---|---|
| Most common shot | 19.5% | 18.2–20.7 | 48.6% | 2.373 | 0.0% | 0.018 |
| Markov, order 1 | 42.7% | 41.7–43.5 | 81.5% | 1.476 | 0.9% | 0.141 |
| Markov, order 2 | 43.3% | 42.3–44.3 | 81.7% | 1.476 | 0.8% | 0.174 |
| HMM, 4 states | 27.1% | 26.0–28.2 | 69.2% | 1.987 | 6.7% | 0.060 |
| HMM, 8 states | 42.0% | 41.1–42.9 | 77.8% | 1.594 | 1.5% | 0.122 |
| HMM, 16 states | 42.9% | 42.0–43.8 | 80.4% | 1.501 | 1.3% | 0.142 |
| LightGBM, strict | 44.9% | 43.7–45.9 | 82.1% | 1.453 | 3.0% | 0.213 |
| LightGBM, default, no player ids | 46.3% | 45.2–47.5 | 85.3% | 1.343 | 1.9% | 0.256 |
| LightGBM, default | 47.4% | 46.3–48.5 | 85.6% | 1.348 | 2.9% | 0.271 |
| LightGBM, at contact | 47.7% | 46.5–49.0 | 86.4% | 1.323 | 3.2% | 0.277 |
| LightGBM, leaky (demo only) | 48.2% | 47.0–49.4 | 87.0% | 1.307 | 3.2% | 0.285 |

* Top-1 CI = 2.5–97.5 percentile of a bootstrap over matches.
* ECE = expected calibration error of the top-1 probability (15 bins).
* Targets are every stroke from the 2nd on with a known type; the model outputs all 18 types,
  though the two serves never occur after stroke 1. The earlier 49% / 58.5% figures were on 10
  grouped classes and used fields we now treat as leaky, so they are not comparable.

### LightGBM feature sets

All use raw fields of strokes t, t-1, t-2 plus rally context (stroke number, rally, set, pre-rally
score from the hitter's side, hitter and opponent names). No hand-engineered features.

| Set | What it adds | When the prediction is made |
|---|---|---|
| strict | everything about strokes ≤ t except where stroke t lands | as stroke t leaves the racquet |
| default | + where stroke t lands (= the next hitter's contact point) | as the next hitter reaches the shuttle |
| **at contact (chosen)** | + both players' positions and the hit height at the next contact | at the instant of contact; mel's choice, 2026-12-12 |
| leaky (demo) | + the next stroke's own backhand / around-head flags | never valid; shows what a leak looks like |

The leak audit is in [Leakage audit](#leakage-audit-of-the-raw-shuttleset-fields) below.

## Visual checks

| | |
|---|---|
| ![calibration](results/figures/calibration.png) | ![per-class](results/figures/per_class_recall.png) |

Confusion matrices: [Markov order 2](results/figures/confusion_markov2.png),
[LightGBM default](results/figures/confusion_lgbm_default+reg.png),
[LightGBM at contact](results/figures/confusion_lgbm_contact+reg.png).

## Leakage audit of the raw ShuttleSet fields

Task: predict the type of stroke t+1 from strokes 1..t of the same rally.
Each row of the data is one stroke; "target row" = the row of stroke t+1.
Evidence below comes from `scripts/audit_fields.py` (dev matches + test matches pooled; nothing is fitted).

### Fixed in the loader (`rallychain/data.py`)

| Field | Problem | Evidence | Fix |
|---|---|---|---|
| `player` (A/B) | A is always the match winner | A won 93/94 matches (the other is 1-1 in sets) | Replaced by `hitter` / `opponent` names |
| `roundscore_A/B` | Score **after** the rally, so it encodes who wins the rally | First rally of every set reads 1-0 or 0-1 | Pre-rally score = previous rally's post-rally score (0-0 for rally 1), given from the hitter's side |
| `win_reason`, `lose_reason`, `getpoint_player` | Rally outcome | Filled on 96.6% of last strokes, 0.0% of other strokes | Never an input |
| `server` = 3 | Marks the last stroke of the rally | 7,556 of 7,622 last strokes; never on a middle stroke | Dropped (1 = serve, otherwise redundant with `ball_round`) |
| Target row's `landing_*` | Where the predicted shot itself lands | Mutual information with the target type 0.77 nats, close to the previous shot type (0.93) | Never an input |
| Target row's `backhand`, `aroundhead` | How the predicted shot itself is struck | MI 0.12 nats each | Excluded, except in the `leaky` demo run |
| `db` | Constant 0 | — | Dropped |
| `time`, `frame_num` | Absolute video clock, not a stroke property | — | Dropped (flight time would be an engineered feature) |

### Decisions on borderline fields

| Field | Why it might leak | Effect on LightGBM top-1 | Current default |
|---|---|---|---|
| Stroke t's `landing_x/y/area/height` | It is exactly where the next hitter meets the shuttle (`hit_xy(t+1) == landing_xy(t)` on 100% of strokes), so it is only known once the shuttle arrives | strict 44.9% → default 47.4% (+2.5) | **Used** (mel, 2026-12-12) |
| Target row's player / opponent position and `hit_height` | Positions at the moment of contact, i.e. the same instant the shot is played | default 47.4% → at contact 47.7% (+0.3) | **Used**: mel chose prediction at the moment of contact (2026-12-12) |
| `flaw` (2.6% of strokes) | A hindsight quality label from the annotator, not something seen live | not measured separately (MI 0.03 nats) | Used on past strokes only |
| `hitter`, `opponent` names | Not a leak, but unseen players in a fold get no benefit | no ids 46.3% → with ids 47.4% (+1.1) | Used |

The `leaky` run (at contact + the target stroke's own backhand / around-head flags) reaches 48.2%,
which shows how a small leak looks like a real gain.

## Running it

```bash
pip install -r requirements.txt
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wywyWang/CoachAI-Projects ~/data/coachai-projects
export RALLYCHAIN_DATA=~/data/coachai-projects     # default location

python scripts/audit_fields.py                     # leak audit numbers
python scripts/run_seq_baselines.py                # majority, Markov 1/2, HMM 4/8/16/32
python scripts/run_lgbm.py strict+reg default+reg contact+reg leaky+reg default+noid+reg
python scripts/make_figures.py                     # results table + figures
```

CPU only. Markov runs in seconds, LightGBM in about 2 minutes per feature set, the HMMs in
minutes (16 states) to about an hour (32 states).

## Layout

```
rallychain/data.py        loader: dedupe, homography, shot names, pre-rally score, hitter/opponent
rallychain/splits.py      locked test set + 5 CV folds (men's/women's and years balanced)
rallychain/tasks.py       next-shot targets on the dev matches
rallychain/markov.py      order-1 and order-2 Markov chains
rallychain/hmm.py         discrete HMM, batched Baum-Welch
rallychain/lgbm_features.py  raw-field lag table and feature sets
rallychain/metrics.py     top-1/3, NLL, ECE, macro-F1, bootstrap CI
splits/                   test_matches.csv (locked), matches.csv, cv_folds.csv
```
