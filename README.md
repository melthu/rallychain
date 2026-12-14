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

## Best shot: rally win probability (exploratory, Dec 14)

Goal 2 asks for the shot that maximises **P(hitter wins the rally)**. This section builds a rally
win-probability model and uses it to value shots. Everything is 5-fold CV by match on the 80 dev
matches (68,710 strokes in 6,452 rallies with a recorded winner); the 14 locked test matches are
filtered out and `run_value.py` asserts it.

**Setup.** State *s* = the moment the hitter meets the shuttle (same "at contact" inputs as the
next-shot task: strokes 1..t-1, the contact point, both players' positions, hit height, pre-rally
score from the hitter's side). Coordinates are rotated into the hitter's frame. Label = this
stroke's hitter wins the rally (from `getpoint_player`, never an input).

* **V(s)**: P(win) before choosing. **Q(s, a)**: P(win) if shot type *a* is played.
  **Q(s, a, landing)**: also knows where it lands (execution, not just choice).
* **Win probability added** by stroke t, as in VAEP ([Decroos et al. 2019](https://arxiv.org/abs/1802.07127)):
  dV = (1 − V(next state), or the outcome if the rally ends) − V(s).
* **Adjusting for the situation.** Players smash when the lift is short, so raw win rates by shot
  are confounded. In fixed decision contexts I compare shots with a doubly robust (AIPW) estimate
  that uses an out-of-fold Q model and an out-of-fold behaviour policy π(a | s) (what pros play).
  It removes confounding by the *recorded* state only (see caveats).

### How predictable is the rally winner?

| Model (LightGBM unless noted) | Log loss | AUC | AUC ≥ 2 strokes before the end |
|---|---|---|---|
| coin flip | 0.6931 | 0.500 | 0.500 |
| leak probe: which fields are missing, nothing else | 0.6931 | 0.500 | 0.499 |
| context only (stroke no., score, set) | 0.6924 | 0.529 | 0.529 |
| V state + player ids | 0.7000 | 0.507 | 0.496 |
| **V state (main)** | **0.6893** | **0.548** | **0.531** |
| Q state + shot type | 0.6883 | 0.552 | 0.529 |
| Q state + shot type + landing | 0.6625 | 0.606 | 0.528 |
| GRU over the whole rally, V head | 0.6915 | 0.538 | 0.517 |

![calibration](results/value/figures/calibration.png)

* V is well calibrated but rarely far from 50% (range 0.31–0.69). **More than 2 strokes before the
  end, the winner is close to a coin flip** (AUC ≈ 0.53) from what ShuttleSet records. The value
  of a shot shows up mostly in the last two strokes, which is why the results below are dominated
  by finishing and forcing shots. My guess is that the missing pieces are shuttle speed and
  height, which the data does not have (video could add them).
* **Player ids make it worse** (AUC 0.507): a player's win rate in the other folds is
  *anti*-predictive of their rallies in the held-out fold (leave-one-out bias with only 3–17
  matches per player). Value models here use no ids.
* An earlier version scored AUC 0.62 with a TD target. It was a nested-CV leak (the TD targets for
  training rows came from V models that had seen the held-out fold). Fixed with nested folds; the
  TD model now equals the direct Q model.

### Which shot, where? (adjusted for the situation)

![contexts](results/value/figures/contexts_aipw.png)

P(hitter wins the rally), AIPW, 95% CI from a bootstrap over matches
(`results/value/contexts_aipw.csv`):

| Situation (n) | Shot (share) | Adjusted P(win) | vs first shot, points |
|---|---|---|---|
| Rear court, overhead, > 4.5 m (18.4k) | smash (23%) | 54.1 [51.2, 56.8] | — |
| | half smash (16%) | 51.3 [48.3, 54.4] | −2.8 [−6.9, +1.2] |
| | drop (24%) | 50.2 [47.8, 52.5] | −3.9 [−7.6, −0.2] |
| | passive drop (9%) | 46.6 [42.6, 49.8] | −7.6 [−12.4, −2.6] |
| | clear (29%) | 46.5 [45.0, 47.9] | −7.7 [−10.9, −4.5] |
| Mid court, overhead, 2.5–4.5 m (1.8k) | smash (21%) | 63.9 [53.9, 73.7] | — |
| | drive (37%) | 47.8 [41.5, 53.8] | −16.0 [−25.0, −6.0] |
| Front court, above the net (1.5k) | net kill (48%) | 70.7 [64.6, 77.2] | — |
| | net (25%) | 57.7 [50.4, 64.6] | −13.0 [−20.9, −5.1] |
| Front court, below the net (23.9k) | net (39%) | 47.3 [46.4, 48.2] | — |
| | lift (41%) | 48.8 [47.2, 50.6] | +1.4 [−0.3, +3.8] |
| | push (14%) | 48.2 [44.9, 51.4] | +0.9 [−2.3, +4.2] |
| Returning a smash (6.1k) | short return / block (84%) | 46.2 [44.7, 47.8] | — |
| | long return (7%) | 41.3 [31.2, 49.8] | −4.9 [−15.0, +4.4] |
| | defensive return drive (8%) | 46.5 [38.9, 54.2] | +0.2 [−7.9, +8.1] |

* **Smash vs half smash from the rear court**: the smash ends more rallies both ways (13.3%
  winners / 8.5% errors vs 7.0% / 6.4%) and nets out ~3 points better, but the CI includes zero.
  Smash beats drop by ~4 points and clear by ~8 points.
* A clear loses about 3 points of win probability on average (dV, it hands over the attack);
  a passive drop is just as bad.
* Below the net in the front court all options are within ~1.5 points of each other: at elite
  level, the net-vs-lift choice is roughly balanced.

### Court maps

Best shot by contact point (highest modelled Q among shots pros actually play there, π ≥ 5%), and
smash vs drop / half smash by contact point:

| | |
|---|---|
| ![best shot](results/value/figures/best_shot_map.png) | ![overhead](results/value/figures/overhead_maps.png) |

* The modelled smash advantage grows as the contact point gets closer to the net (smash − drop:
  +4.5 points at the back line, +10 points at mid court). Left/right hardly matters to the model.
* Below the net: drop from deep defensive positions, defensive drive from mid court, push from
  the front. These margins are only 1–4 points and not individually tested, so read them as
  hints.

Where to aim (mean win probability added, by where the shot landed; raw, not adjusted):

![landing](results/value/figures/landing_maps.png)

* **Smashes that land wide or deep** (near the sidelines, or past ~4.5 m) add +6 to +19 points;
  smashes into the middle of the mid court add only +2 to +5. Half smashes show the same
  pattern, weaker. Drops that land wide and deep (~4 m) lose value.

One rally, valued shot by shot:

![rally](results/value/figures/rally_trace.png)

### A shot policy from the Q-values (goal 3, first step)

Greedy policy: at every stroke ≥ 2, play the shot with the highest Q(s, a) among shots pros play
there at least *k*% of the time. Scored as a **one-step deviation** (change this stroke, then
play on as the pros did) with the direct method and a doubly robust estimator:

| Allowed shots (π ≥) | Agrees with pros | Gain, direct (points) | Gain, doubly robust (points) | Most recommended |
|---|---|---|---|---|
| 20% | 42% | +0.8 | +0.7 [0.2, 1.2] | net 26%, smash 15%, block 11%, lift 11% |
| 10% | 33% | +1.8 | +2.2 [1.3, 3.1] | smash 24%, push 24%, net 15% |
| 5% | 25% | +2.6 | +2.7 [1.4, 4.1] | push 36%, smash 31%, net 6% |

The model says "attack more and push instead of netting/lifting". The gain is small and
model-based, and a full policy over whole rallies needs a rally simulator (next-shot model +
landing model + value model rolled out), which is the natural next step.

### Other findings

* **Pressure** (a player on 18+ and the gap ≤ 2; 319 rallies): rallies are longer (12.1 vs 10.6
  strokes, CI 11.1–13.2), errors per stroke drop (4.9% vs 6.2%), and rear-court smashing goes up
  (27% vs 22%). Players get safer *and* more aggressive at once: fewer free errors, more forcing.
* **Shared-encoder GRU** (one encoder, heads for V, Q and next shot; `scripts/run_seq_value.py`):
  no better than LightGBM on value, and its next-shot head gets 46.5% top-1 / 85.4% top-3 /
  NLL 1.334 vs LightGBM at contact 47.7% / 86.4% / 1.323. Full rally history adds nothing
  beyond the last ~3 strokes here.
* **Players** (`results/value/players.csv`, ≥ 1,500 strokes): Axelsen adds the most win
  probability per stroke (+1.0 point), almost all from attacking shots (+6.0 per attack). Every
  player loses value on lifts and clears. A starting point for the playstyle case study (goal 4).

### Caveats

* **Confounding.** AIPW adjusts only for what is recorded. Shuttle speed and height, deception,
  and how well the incoming shot was played are not in the data. Smashes are chosen off weak
  lifts in ways the coordinates only partly capture, so attacking shots are probably still
  flattered.
* Q is estimated from the same choices it judges. For shots pros rarely play in a situation it
  extrapolates, so the policy and maps only consider shots with π ≥ 5% and AIPW clips π at 3%.
* dV and the landing maps mix choice with execution: a smash that lands on the line is credited
  for being a good smash, not only for being a smash.
* Left/right assumes the camera sits behind the near player and ignores handedness.

## Running it

```bash
pip install -r requirements.txt
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wywyWang/CoachAI-Projects ~/data/coachai-projects
export RALLYCHAIN_DATA=~/data/coachai-projects     # default location

python scripts/audit_fields.py                     # leak audit numbers
python scripts/run_seq_baselines.py                # majority, Markov 1/2, HMM 4/8/16/32
python scripts/run_lgbm.py strict+reg default+reg contact+reg leaky+reg default+noid+reg
python scripts/make_figures.py                     # results table + figures

python scripts/run_value.py                        # win-probability models, ~3 min
python scripts/analyze_value.py                    # contexts, AIPW, maps, policy, ~1 min
python scripts/run_seq_value.py                    # shared-encoder GRU, ~7 min (needs torch)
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
rallychain/value.py       win-probability state table (hitter frame, contact point, rally label)
splits/                   test_matches.csv (locked), matches.csv, cv_folds.csv
```
