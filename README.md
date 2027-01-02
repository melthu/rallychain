# RallyChain: Shot prediction and strategy analysis for badminton from match video

*Working draft, December 20, 2026. All results are on development data. The test set is unscored.*

## Abstract

We model elite singles badminton at the level of individual shots. The target system reads broadcast
video, extracts stroke records, and predicts and values shots. Data are ShuttleSet and ShuttleSet22:
94 matches and about 82k strokes. Fourteen matches are locked for a single final test. On 72 tuning
matches with 5-fold match-level cross-validation, LightGBM with engineered rally, match-memory and
tempo features predicts the next shot type (18 classes) with NLL 1.246 and 50.4% top-1 accuracy,
against 1.321 and 47.9% for raw fields. Rally
outcome is hard to predict: win-probability AUC is 0.556. A rally simulator built from the next-shot
and rally-end models matches real rally length, error share and shot mix within 1.4 points. It
reproduces the one-shot best-shot gain (+2.8 points), which rests on shots professionals rarely
play in that state. A reconstruction prototype classifies shot type
from geometry with 77.8% top-1 accuracy.

## 1. Goals

| # | Goal | Question |
|---|---|---|
| 1 | Next shot | What shot comes next, and where does it land? |
| 2 | Best shot | Which shot maximises P(win rally)? |
| 3 | Shot policies | Which rally-level plan performs best in simulation? |
| 4 | Playstyles | How do top players' styles differ, and are they stable? |
| 5 | Tailoring | Can goals 1–3 adapt to one player from few matches? |
| 6 | Perception | Can video be converted to stroke records and a 3D rally? |

## 2. Data

ShuttleSet (2018–2021) and ShuttleSet22: 94 elite singles matches, about 82k strokes after
deduplication. All 18 shot types are kept. Coordinates are mapped to court space by per-match
homography. Fields that leak the target are removed (Appendix B).

## 3. System

```
 video ──► rally reconstruction ──► stroke records x̂ / 3D rally ──► game models (goals 1–5)
                               ▲
          ShuttleSet labels x ─┘
```

Game models train on ShuttleSet labels x. Perception produces x̂ from video. The gap between game-model scores on x̂
and on x is tracked as a guardrail.

* **Next shot.** Inputs are the previous strokes and the state at contact, in the hitter's frame.
  Outputs are an 18-way softmax and a Gaussian-mixture landing point per type (Appendices B–C).
* **Best shot.** V(s) = P(hitter wins rally | s). Q = P(winner) + P(in)·(1 − E[V(s′)]). Policies
  are evaluated with doubly-robust off-policy estimators (Appendix D).

## 4. Evaluation

### 4.1 Splits

```
 94 matches ─┬─ 14 test    locked; scored once, at the end (13 have video)
             ├─  8 canary  outside CV; checked every 10 accepted changes
             └─ 72 tuning  5 folds by match; split A (reported), split B (confirmation)
```

### 4.2 Notation

| Symbol | Meaning |
|---|---|
| h(t) | Strokes 1..t with all fields; the contact state of t+1 (both players' positions, hit height); score, set, earlier rallies |
| a | A shot: type (one of 18) and landing point xy |
| o | Outcome of a shot: in, net, out or winner |
| s, s′ | State with a player about to hit; state after a lands |
| V(s) | P(the player about to hit wins the rally) |
| x, x̂ | ShuttleSet labels; stroke records produced by rally reconstruction from video |
| DR | Doubly robust off-policy estimate from real rallies |

### 4.3 Models, metrics and gates

Each model has one climbed metric and a set of gates. Values in brackets are the current best.
Entries marked * are proposed and not yet confirmed.

| Model | Output | Ground truth | Climbed metric | Gates | Human check |
|---|---|---|---|---|---|
| Perception | x̂ and 3D rally from video | x on the same rallies | Stroke F1 (hit time ±3 frames, hitter, type); median landing error must not worsen | ≥ 95% of rallies found; F1 gate after first baseline*; 3D physics checks | 3D replay looks right |
| 1 Next shot | P(type) · p(xy \| type); P(o \| a, h) | Stroke t+1 and its outcome | NLL of the played type (1.246), then of its outcome | Top-1 ≥ 50%; top-3 ≥ 88%; NLL ≤ 1.27; ECE ≤ 2% | Top-3 plausible ≥ 90% |
| 2 Best shot | V(s); Q(s,a) = P(winner) + P(in)·(1 − E[V(s′)]); a* = argmax Q over options with ≥ 5% support | Rally winner (V); DR estimate (a*) | Log loss of V (0.689) | V: AUC ≥ 0.56, ECE ≤ 2%; a*: DR gain ≥ 2 pts, 95% CI > 0 | Advice sound ≥ 70% |
| 3 Policy | π(a \| s), kept close to professional play | DR estimate; simulated vs real rallies | DR win-rate gain at fixed closeness to pro play* | Simulated stats within 2 pts of real; real-vs-sim AUC ≤ 0.60; gain ≥ 3 pts | Fake spotted ≤ 60% |
| 4 Playstyle | Profile z ± uncertainty per player | Same player, other half of matches (features residualised on gender, year, dataset) | Re-identification top-5 of 28 | ≥ 60% (chance 18%); split-half r ≥ 0.6; ARI ≥ 0.6 | Profiles ring true |
| 5 Tailored | Models 1–3 with a shrunk per-player adapter | Player's held-out matches | NLL gain vs shared model | Gain > 0 for ≥ 80% of players with ≥ 5 matches; none worse by > 0.01 | Blind A/B |
| Video gap | NLL(x̂) − NLL(x) for a fixed small model | Real outcomes on every labelled stroke | Not climbed (guardrail) | Next-shot top-1 within 2 pts of x | — |

### 4.4 Rules

* A change is accepted if its paired per-fold gain exceeds 2 SE and holds on ≥ 4 of 5 folds on
  split A, and exceeds 1 SE on split B. Each gain is averaged over 3 seeds. Gates change only with
  mel's approval.
* All scores are out-of-fold. x̂ for a match comes only from a rally reconstruction model not trained on it.
* Video scores use every labelled stroke as a target. A missed rally counts as wrong.
* Best shot, policy and the 3D rally lack direct ground truth, so human checks weigh more there.
* Final run: retrain on all 80 development matches and score once on the 14 test matches, on x and x̂.
* Configuration: `rallychain/eval/spec.json`. Run log: `results/ledger.jsonl` (Appendix A).

## 5. Results

The table reports 72 tuning matches, split A, averaged over 3 seeds. Split B agrees within 0.006 NLL.

**Table 1. Next shot (18 classes).**

| Model | NLL ↓ | Top-1 | Top-3 | ECE |
|---|---|---|---|---|
| LightGBM, raw fields at contact | 1.321 | 47.9% | 86.4% | 2.5% |
| Transformer + match memory | 1.345 | 46.7% | 85.0% | 2.1% |
| Blend of the two above | 1.299 | 48.4% | 86.6% | 1.0% |
| LightGBM + hitter frame, rally, match memory | 1.269 | 49.5% | 87.6% | 1.8% |
| + second memory block, tempo (lgbm_fe5) | 1.246 | 50.4% | 88.3% | 1.5% |
| lgbm_fe5 + within-match player adapter (Table 4; incumbent)* | 1.229 | 50.9% | 88.7% | 1.6% |
| *Gate* | ≤ 1.27 | ≥ 50% | ≥ 88% | ≤ 2% |

\* Scored on refits of lgbm_fe5 with nested folds (shared NLL 1.248 on the same rows); gain 0.019
over that refit.

**Table 2. Rally win probability.**

| Model | Log loss ↓ | AUC | ECE |
|---|---|---|---|
| LightGBM | 0.689 | 0.547 | 0.3% |
| Trees (ends-now/wins + hazard split) + regularised logistic regression (incumbent) | 0.688 | 0.556 | 0.2% |
| *Gate* | | ≥ 0.56 | ≤ 2% |

**Other goals.**

* **Playstyles:** 27 players fall into 4 style families (Appendix F). Table 3 scores the profiles
  on the 72 tuning matches: 28 players with ≥ 2 matches, 100 random match halves.

**Table 3. Playstyle profiles (re-identification from half of a player's matches).**

| Profile | Re-ID top-5 | Split-half r | ARI |
|---|---|---|---|
| Gender, year and dataset only (control, no play) | 68.3% | 0.72 | 0.61 |
| 11 shot-choice and outcome measures (incumbent) | 56.7% | 0.27 | 0.05 |
| + tempo and court position, learned feature weights | 61.6% | 0.29 | 0.16 |
| *Gate* | ≥ 60% | ≥ 0.6 | ≥ 0.6 |

  The control row uses the raw protocol and passes two gates without any play data, so every other
  row is residualised on those three facts. The best candidate gains 4.8 ± 3.6 points (7.1 ± 4.1
  with tournament-disjoint halves), below the 2 SE accept rule; the incumbent stands.
* **Perception:** shuttle tracking reaches precision 0.90 and recall 0.85 within 10 px. Shot type
  from geometry reaches 77.8% top-1 given true hits.
* **Tailoring:** the shared model (lgbm_fe5) is frozen; adapters add a shrunk offset to its logits.
  Shrinkage is chosen by inner CV on nested out-of-fold logits, so no fold sees its own labels.
  Eligible players: ≥ 5 of the 72 tuning matches (10 players).

**Table 4. Next shot tailored to a player (gain = shared NLL − tailored NLL on held-out matches).**

| Adapter | Mean gain | Players gaining | Worst loss |
|---|---|---|---|
| Per-player offset learned from the player's other matches | −0.0005 | 37% | 0.002 |
| Offset learned online from the player's earlier rallies in this match | +0.0143 | 93% | 0.000 |
| + offset per previous shot type, older rallies down-weighted (incumbent) | +0.0173 | 93% | 0.000 |
| *Gate* | > 0 | ≥ 80% | ≤ 0.01 |

  Cross-match adaptation does not help: residuals of one player in different matches are slightly
  anti-correlated (−0.0006 ± 0.0002), against +0.003 for two halves of one match, and the gain with
  1, 2, 4 or 8 matches seen is −0.0004, −0.0005, −0.0006, −0.0011. The online adapter is causal and
  learns within the match: gain 0 at rally 1, +0.005 by rallies 7–11, +0.027 after rally 42. Both
  steps pass the accept rule on splits A and B (5/5 folds). Canary: NLL 1.239 → 1.222, 13 of 14
  players gain.
* **Rally end.** For each stroke, given the shot played and the state at contact, a LightGBM
  model predicts continue, winner, out or net. It is the outcome factor of goal 1 and the
  rally-end step of the simulator. Labels are the last stroke's recorded reason (99.6% agree with
  the recorded point winner); rallies without a recorded winner leave their last stroke unlabelled.

**Table 5. Rally end (P(continue / winner / out / net | shot played, state)).**

| Model | Log loss ↓ | AUC, rally ends | ECE |
|---|---|---|---|
| Frequencies by shot type and serve | 0.369 | 0.667 | 0.2% |
| LightGBM, lgbm_fe5 inputs + shot played (incumbent) | 0.357 | 0.724 | 0.2% |
| *Gate (proposed)* | | | ≤ 2% |

  The gain passes the accept rule (0.012 ± 0.001, 5/5 folds; split B 0.012). Outcome memory of
  earlier rallies, the shot's expected landing point, no player ids, and smaller or larger trees
  all tie or lose.
* **Rally simulator (goal 3).** A rally is generated stroke by stroke from a real serve state, with
  the real earlier rallies of the match as memory:

```
 state at contact ─► shot type ~ next-shot model (lgbm_fe5; serves: P(type | server))
                  ─► outcome   ~ rally-end model (Table 5)
                  ─► execution: copy a real transition with the same type and outcome from the
                     k = 10 nearest contact states (hitter's frame): landing point, flags, the
                     next contact (both players' positions, hit height, flight time)
                  ─► continue with the opponent, or end the rally
```

  Transitions are drawn first from earlier rallies of the same match, otherwise from the training
  matches. P(winner) and P(error) are rescaled once per fold so that simulated rallies of the
  training matches match their real length and error share (closed loop; compounding errors
  otherwise lengthen rallies by about 3%). Realism is judged on held-out rallies against
  simulations from the same serve states. The judge is a rally-level LightGBM (length, ending,
  shot mix, first and last shots, shot-group transitions, landing spread, tempo, footwork reach,
  backhand and around-head rates), fixed before any screen. Simulated shot types are hidden at
  ShuttleSet's unlabelled rate (26% of serves).

**Table 6. Rally simulator (72 tuning matches, split A, 3 seeds; split B, 1 seed).**

| Sampler | NLL per stroke ↓ | Max stat gap (pts) | Real-vs-sim AUC ↓ | Split B AUC |
|---|---|---|---|---|
| Nearest training transition | 1.544 | 1.37 | 0.673 | 0.685 |
| + same-match transitions, length calibration (incumbent) | 1.544 | 1.40 | 0.648 | 0.645 |
| *Gate (proposed)* | | ≤ 2 | ≤ 0.60 | |

  NLL per stroke = −log P(type) − log P(outcome | type), teacher-forced on held-out rallies,
  serves included; samplers do not change it. Simulated rallies average 10.84 strokes (real
  10.77) and 66.1% end in an error (real 65.5%); every shot type's share is within 0.8 points.
  On shot content alone (length, ending, mix, sequences) the judge reaches 0.57. The remaining
  signal is in copied footwork and timing details (reach, backhand rate, tempo); nine other
  sampler variants (more or fewer neighbours, reach matching, phase matching, stitching real rally
  segments, player-specific transitions) tie.
* **Best shot in the simulator.** The greedy policy of Appendix D (argmax Q among shots with
  P ≥ 5%) is played inside the simulator, on every held-out fold.

**Table 7. Greedy best-shot policy in the simulator (split A; gains in P(win rally), 95% CI by match).**

| Setting | Gain (pts) |
|---|---|
| One shot, then both players follow the simulator (2,500 states) | +2.8 [1.5, 4.1] |
| Same, random allowed shot (placebo) | −0.2 [−1.3, 1.1] |
| One shot, only shots with P ≥ 20% | +0.7 [−0.5, 1.7] |
| One shot, only shots with P ≥ 40% | +0.4 [−0.8, 1.7] |
| Whole rally, server follows the policy | +8.4 [7.5, 9.3] |
| Whole rally, receiver follows the policy | +9.4 [8.5, 10.3] |
| *Doubly robust estimate from real rallies (one shot)* | *+2.3 [1.4, 3.3]* |

  The simulator reproduces the one-shot estimate, and the placebo is null. The gain comes almost
  entirely from shots pros play less than 20% of the time in that state. In the whole-rally
  setting the policy plays push 38% and smash 28% of its shots (pros: 7% and 8%). The rally-end
  model is calibrated on such rarely played shots where they occur (predicted vs real winner and
  error rates within 1 to 3 points in each probability bin). It cannot see whether the shot was
  feasible (shuttle height and speed), and neither can Q. The simulator shares this blind spot,
  so it does not independently confirm the gain.

## 6. Discussion

* Playstyle gates are not met. Most players have 2–4 tuning matches, so a half-profile often rests on
  one match, and opponent and match conditions dominate it. Shot labels and shuttle speeds also
  correlate between the two players of a match (r 0.4–0.7 for smash, half smash, clear), which
  points to match-level conditions or annotation differences.

* Next-shot prediction passes its NLL, top-1, top-3 and ECE gates. The landing gate is not yet
  measured. Most of the gain comes from match-level context and tempo. Player style, as seen through
  shot labels, is specific to the match: what transfers is learned from the current match, not from a
  player's history.
* Rally outcome is close to chance until the last two strokes. Video features such as shuttle speed
  and height may be required, so best-shot results are preliminary.
* The simulator matches real rallies on length, errors and shot mix and is hard to tell apart on
  shot content (judge AUC 0.57). Copied footwork and timing still give it away (0.65 against a
  0.60 gate). The best-shot gain is real within the models but rests on rarely played shots whose
  feasibility the labels do not record. Shuttle height and speed from video are needed to test it.
* Perception is the critical dependency. Next steps are a learned hit detector and measuring stroke
  F1 on dev matches with video.

## Reproducing

```bash
pip install -r requirements.txt
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wywyWang/CoachAI-Projects ~/data/coachai-projects
python scripts/eval/selftest.py                                        # scorers + test lock
python scripts/eval/run.py g1 lgbm_contact --splits A B --seeds 0 1 2   # score a model
python scripts/eval/compare.py g1 <candidate>                          # accept rule
python scripts/eval/status.py                                          # result tables
G4_INCUMBENT=style11 python analysis/playstyles/g4_climb.py style11+tempo@diag  # playstyle (G4)
python scripts/eval/run.py g1b end_lgbm_frame+rally+memory+memory2+tempo --splits A B --seeds 0 1 2  # rally end
python scripts/sim/eval_sim.py --config match_caltr --split A --seed 0   # simulator (G3), ~8 min
python scripts/sim/best_shot_sim.py --config match_caltr                  # best shot in the simulator, ~20 min
python scripts/sim/check_features.py                                      # sim features == model features
```

To add a model, register it in `rallychain/eval/models.py` as `fit_predict(table, test_fold, seed)`.
The test set opens only with `RALLYCHAIN_UNLOCK_TEST=final-test-run`.

## Code layout

```
rallychain/data.py, splits.py   loader (with test lock) and match roles/folds
rallychain/eval/                spec, scorers, model registry, ledger, accept rule
rallychain/nn/, value.py, ...   next-shot and win-probability models
rallychain/sim/                 rally-end model, simulator, analog sampler (goal 3)
scripts/eval/, scripts/review/  harness and review-page scripts
scripts/sim/                    simulator scoring, best-shot re-check, off-policy calibration
analysis/playstyles/            goal 4
video/                          reconstruction prototype
splits/                         test (locked), canary, folds
```

---

# Appendices

The appendices keep the detailed write-ups from earlier work, unchanged. Appendices B to D used the
older 80-match folds, so their numbers can't be compared with Section 5.

## Appendix A. Evaluation harness details (Dec 17)

Every model for every goal is scored the same way, and every try is logged. Numbers in Appendices B–D are from before Dec 17 (80 dev matches, old folds) and are **not** comparable with the
harness numbers.

```
 94 matches ─┬─ 14 test    LOCKED (mel, Dec 11). data.load_strokes skips their files; asserted everywhere.
             ├─  8 canary  out of CV and training; scored only by scripts/eval/canary_check.py
             └─ 72 tuning  5 folds, women's/men's x year stratified, two shuffles:
                              split A (seed 0) = where every number comes from
                              split B (seed 1) = must agree before a change is accepted
```

| Piece | Where | What it does |
|---|---|---|
| Spec | `rallychain/eval/spec.json` | goals G1-G6, primary metric, gates, accept-rule numbers. The one file to edit. |
| Splits | `rallychain/splits.py`, `splits/folds.csv` | roles + fold_a / fold_b for the 72 (written once, never drifts) |
| Scorers | `rallychain/eval/scorers.py` | `score_g1` ... `score_g6`: overall + per-fold metrics; `check_gates` |
| Models | `rallychain/eval/models.py` | registry: a model = `fit_predict(table, test_fold, seed)`; canary comes free |
| Ledger | `results/ledger.jsonl` | append-only: every run, baseline, decision and canary check, with git sha |
| Accept | `rallychain/eval/accept.py` | the hillclimb rule (below) |

**Accept rule** (primary metric, per-fold gains paired, each side averaged over 3 seeds):
mean gain > 2 SE and better on ≥ 4 of 5 folds on split A, **and** mean gain > 1 SE on split B.
If the candidate is not shown better, it still wins a tie when it is simpler and the incumbent is not
shown better. After every 10 accepted changes in a goal, `compare.py` asks for a canary check.

G3 (simulator), G5 (tailoring) and G6 (video) have no model yet: their scorers exist with the
interface the model has to fill, and `scripts/eval/selftest.py` checks them on synthetic data.

```bash
python scripts/eval/selftest.py                                       # seconds
python scripts/eval/run.py g1 lgbm_contact --splits A B --seeds 0 1 2  # ~10 min
python scripts/eval/run.py g1 nn_C_memory  --splits A B --seeds 0 1 2 --threads 2
python scripts/eval/blend.py nn_C_memory lgbm_contact --splits A B --seeds 0 1 2
python scripts/eval/run.py g2 value_lgbm   --splits A B --seeds 0 1 2  # ~1 min
python scripts/eval/compare.py g1 <candidate>                         # accept rule, logged
python scripts/eval/canary_check.py g1                                # incumbent on the 8 canary
python scripts/eval/status.py --md results/eval_status.md             # tables below
```

### Baselines on the new folds (Dec 17; 3 seeds; metrics averaged over seeds)

| Goal | Model | Split | Primary | Top-1 | Top-3 | ECE | Landing median |
|---|---|---|---|---|---|---|---|
| G1 next shot | LightGBM at contact | A / B | NLL 1.321 / 1.323 | 47.9% / 47.5% | 86.4% / 86.3% | 2.5% / 3.0% | – |
| G1 next shot | Transformer + match memory (C) | A / B | NLL 1.345 / 1.341 | 46.7% / 46.7% | 85.0% / 85.2% | 2.1% / 3.3% | 2.34 m |
| G1 next shot | **Blend C + LightGBM (incumbent)** | A / B | **NLL 1.299 / 1.297** | 48.4% / 48.2% | 86.6% / 86.6% | 1.0% / 1.6% | 2.34 m |
| G2 win prob. | Value LightGBM (incumbent) | A / B | log loss 0.6894 / 0.6896 | AUC 0.547 / 0.547 | | 0.3% / 0.3% | |

* The blend beat LightGBM under the accept rule: NLL gain 0.023 ± 0.003 (SE) on split A, all 5 folds;
  0.026 ± 0.002 on split B. It is the logged G1 incumbent.
* Per-seed metrics are averaged here. The Dec 14 numbers averaged the predictions of 3 seeds (a seed
  ensemble), which is a different, larger model; that is one reason C alone scores lower than before.
* Landing median = distance from the expected landing point under the full prediction. The Dec 14
  1.50 m figure assumed the true shot type was known.
* Canary check (fit on all 72, scored on the 8 canary): LightGBM NLL 1.337 vs CV 1.321; value model
  log loss 0.6874 vs 0.6894. Both ok. The blend's canary check is not due yet (1 of 10 accepts).
* G1 gates passed by the blend: ECE and 5/5 folds vs LightGBM. Not yet: top-1 ≥ 50%, top-3 ≥ 88%,
  NLL ≤ 1.27, landing ≤ 1.40 m. G2: ECE passes; AUC ≥ 0.56 does not; DR gain not measured yet.

## Appendix B. Next-shot baselines and leakage audit (Dec 12)

Markov chain, HMM and LightGBM on raw dataset fields only, 5-fold CV by match on the 80 development
matches. The 14 locked test matches were filtered out at load time.

![accuracy](results/figures/accuracy.png)

### Results before Dec 17 (80 dev matches, old folds; 62,209 target strokes)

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

#### LightGBM feature sets

All use raw fields of strokes t, t-1, t-2 plus rally context (stroke number, rally, set, pre-rally
score from the hitter's side, hitter and opponent names). No hand-engineered features.

| Set | What it adds | When the prediction is made |
|---|---|---|
| strict | everything about strokes ≤ t except where stroke t lands | as stroke t leaves the racquet |
| default | + where stroke t lands (= the next hitter's contact point) | as the next hitter reaches the shuttle |
| **at contact (chosen)** | + both players' positions and the hit height at the next contact | at the instant of contact; mel's choice, 2026-12-12 |
| leaky (demo) | + the next stroke's own backhand / around-head flags | never valid; shows what a leak looks like |

The leak audit is in [Leakage audit](#leakage-audit-of-the-raw-shuttleset-fields) below.

### Visual checks

| | |
|---|---|
| ![calibration](results/figures/calibration.png) | ![per-class](results/figures/per_class_recall.png) |

Confusion matrices: [Markov order 2](results/figures/confusion_markov2.png),
[LightGBM default](results/figures/confusion_lgbm_default+reg.png),
[LightGBM at contact](results/figures/confusion_lgbm_contact+reg.png).

### Leakage audit of the raw ShuttleSet fields

Task: predict the type of stroke t+1 from strokes 1..t of the same rally.
Each row of the data is one stroke; "target row" = the row of stroke t+1.
Evidence below comes from `scripts/audit_fields.py` (dev matches + test matches pooled; nothing is fitted).

#### Fixed in the loader (`rallychain/data.py`)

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

#### Decisions on borderline fields

| Field | Why it might leak | Effect on LightGBM top-1 | Current default |
|---|---|---|---|
| Stroke t's `landing_x/y/area/height` | It is exactly where the next hitter meets the shuttle (`hit_xy(t+1) == landing_xy(t)` on 100% of strokes), so it is only known once the shuttle arrives | strict 44.9% → default 47.4% (+2.5) | **Used** (mel, 2026-12-12) |
| Target row's player / opponent position and `hit_height` | Positions at the moment of contact, i.e. the same instant the shot is played | default 47.4% → at contact 47.7% (+0.3) | **Used**: mel chose prediction at the moment of contact (2026-12-12) |
| `flaw` (2.6% of strokes) | A hindsight quality label from the annotator, not something seen live | not measured separately (MI 0.03 nats) | Used on past strokes only |
| `hitter`, `opponent` names | Not a leak, but unseen players in a fold get no benefit | no ids 46.3% → with ids 47.4% (+1.1) | Used |

The `leaky` run (at contact + the target stroke's own backhand / around-head flags) reaches 48.2%,
which shows how a small leak looks like a real gain.

### Running the older scripts (Dec 12–14)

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

# neural models (CPU, about 8 min per config per seed on 2 threads; memory configs about 4x)
python scripts/run_nn.py A_drop3 C_players C_memory --seeds 3   # configs are listed in run_nn.py
python scripts/blend.py nn_C_memory                # D: blend with LightGBM, weights fit out of fold
python scripts/landing_baseline.py                 # context-free landing reference
python scripts/nn_table.py                         # results/nn_results_table.md + nn_accuracy.png
python scripts/nn_figures.py C_memory B B2_vq      # court view, embeddings, VQ codes
```

CPU only. Markov runs in seconds, LightGBM in about 2 minutes per feature set, the HMMs in
minutes (16 states) to about an hour (32 states).

## Appendix C. Neural next-shot models A–D (Dec 14)

Overnight run, 2026-12-14. Same 5 match folds and the same inner early-stopping split as LightGBM;
the 14 locked test matches are never loaded. All networks use the agreed output contract:
P(type) over the 18 types, then a 3-Gaussian landing mixture per type (sigma floor 30 cm).

![neural results](results/figures/nn_accuracy.png)

**Headline.** A single network now ties LightGBM: the rally transformer with a memory of earlier
rallies in the match (C memory) gets 47.2% top-1 and a type log loss of 1.322 against LightGBM's
47.7% / 1.323. Blending it with LightGBM (D) gives **48.6% top-1, 86.8% top-3, NLL 1.293,
calibration error 1.1%**, above LightGBM on all 5 folds. The blend weight was fit on the other
four folds each time and came out 0.5 every fold, so the two models carry different information.

What each experiment says:

* **Architecture barely matters on its own** (as MT-HTA and HITinnes found): transformer, GRU and
  the stroke-autoencoder model all land at 45.6–46.1% for one seed, about LightGBM without player
  ids. LightGBM trained on the exact tensors the networks see scores the same, so the inputs and
  frame conversion are not the problem. Averaging 3 seeds adds about half a point.
* **History**: the last stroke alone gives 45.4%; all of the rally gives about 45.9% (1 seed each).
  Most of the signal is the previous shot plus where both players are at contact.
* **Contact-time positions** barely change top-1 but lower log loss: 1.364 without them against
  1.348–1.353 for the other one-seed transformer runs.
* **Match memory is the one module that clearly pays** (+0.9 top-1, -0.010 NLL vs A at 3 seeds):
  each stroke attends to summaries of earlier rallies in the same match (each player's strokes and
  who won). It is the input LightGBM cannot see.
* **Player vectors** help top-1 (+0.5) but make log loss and the landing head worse: with 42 players
  and 64 training matches per fold they overfit, even with unknown-player dropout. Matches PR #3's
  finding that player ids hurt the value model.
* **B, mel's autoencoder idea**: the masked stroke autoencoder learns a clean stroke space (figure
  below), but pretraining it did not help prediction (45.7% with pretraining vs 45.9% without, 1
  seed). B2's 128-code vocabulary used only 41 codes and they mostly re-discover the 18 labels
  (type entropy 2.55 nats, 0.15 given the code); a few merge labels the annotators split, e.g.
  drop with passive drop and half smash with back-court drive. Worth revisiting for the playstyle
  study, with the type taken out of the codes' inputs.
* **Landing** is the hard part. Given the true type, the networks' landing density beats a
  context-free per-type mixture (NLL 10.31 vs 10.53, median error of the mean 1.50 m vs 1.82 m),
  mostly by placing depth well; straight vs cross is still close to a coin flip. GRU and player
  versions are worse here even when their type accuracy is better.

| Model | Seeds | Top-1 | 95% CI (by match) | Top-3 | NLL | ECE | Macro-F1 | Landing NLL | Landing error | Folds above the bar |
|---|---|---|---|---|---|---|---|---|---|---|
| Markov, order 2 | — | 43.3% | 42.3%–44.3% | 81.7% | 1.476 | 0.8% | 0.174 | — | — | — |
| LightGBM, no player ids | — | 46.3% | 45.2%–47.5% | 85.3% | 1.343 | 1.9% | 0.256 | — | — | — |
| LightGBM, at contact (the bar) | — | 47.7% | 46.5%–49.0% | 86.4% | 1.323 | 3.2% | 0.277 | — | — | — |
| A: rally transformer (dropout 0.1) | 1 | 45.6% | 44.1%–46.8% | 84.8% | 1.357 | 3.2% | 0.245 | 10.34 | 1.52 m | 0/5 |
| A: rally transformer (dropout 0.3) | 3 | 46.3% | 44.9%–47.7% | 85.3% | 1.332 | 1.6% | 0.245 | 10.31 | 1.50 m | 0/5 |
| A: GRU instead of transformer (dropout 0.1) | 1 | 46.1% | 44.7%–47.3% | 85.1% | 1.346 | 1.9% | 0.245 | 10.63 | 1.59 m | 0/5 |
| A: GRU (dropout 0.3) | 1 | 46.1% | 44.8%–47.4% | 85.2% | 1.339 | 1.5% | 0.243 | 10.67 | 1.72 m | 0/5 |
| A: history = last stroke only | 1 | 45.4% | 44.0%–46.7% | 85.2% | 1.348 | 1.5% | 0.242 | 10.32 | 1.50 m | 0/5 |
| A: history = last 2 strokes | 1 | 45.3% | 43.9%–46.5% | 85.1% | 1.353 | 2.3% | 0.242 | 10.34 | 1.50 m | 0/5 |
| A: history = last 4 strokes | 1 | 45.6% | 44.3%–46.8% | 84.9% | 1.352 | 2.8% | 0.248 | 10.33 | 1.51 m | 0/5 |
| A: without contact-time positions | 1 | 46.0% | 44.9%–47.1% | 84.6% | 1.364 | 2.0% | 0.235 | 10.43 | 1.55 m | 0/5 |
| C: A + player vectors | 3 | 46.9% | 45.4%–48.2% | 85.7% | 1.338 | 2.1% | 0.253 | 10.56 | 1.61 m | 1/5 |
| C: A + memory of earlier rallies | 3 | 47.2% | 45.9%–48.5% | 85.6% | 1.322 | 1.8% | 0.253 | 10.38 | 1.57 m | 1/5 |
| C: GRU + players + memory | 3 | 47.1% | 45.9%–48.3% | 85.6% | 1.326 | 1.7% | 0.250 | 10.59 | 1.81 m | 1/5 |
| B: stroke autoencoder + transformer | 1 | 45.7% | 44.3%–47.0% | 84.8% | 1.353 | 2.2% | 0.240 | 10.31 | 1.44 m | 0/5 |
| B: same, no autoencoder pretraining | 1 | 45.9% | 44.4%–47.2% | 85.0% | 1.347 | 2.3% | 0.250 | 10.35 | 1.52 m | 0/5 |
| B2: + 128-code shot vocabulary (VQ) | 1 | 44.8% | 43.5%–46.1% | 84.3% | 1.375 | 3.7% | 0.234 | 10.35 | 1.59 m | 0/5 |
| D: GRU (A) + LightGBM | — | 48.3% | 47.0%–49.6% | 86.8% | 1.299 | 1.0% | 0.271 | — | — | 5/5 |
| D: C players + LightGBM | — | 48.1% | 46.8%–49.4% | 86.6% | 1.307 | 1.8% | 0.273 | — | — | 5/5 |
| D: C memory + LightGBM | — | 48.6% | 47.3%–49.9% | 86.8% | 1.293 | 1.1% | 0.271 | — | — | 5/5 |
| D: C GRU + players + memory + LightGBM | — | 48.4% | 47.1%–49.6% | 86.7% | 1.298 | 1.4% | 0.270 | — | — | 5/5 |
| Landing reference: per-type mixture, no context | — | — | — | — | — | — | — | 10.53 | 1.82 m | — |

Seeds = models averaged per fold (3-seed rows are seed ensembles; 1-seed rows are single models,
so compare like with like). "Folds above the bar" counts folds where top-1 beats LightGBM at
contact. Landing NLL is -log density per court unit² (1 unit ≈ 2 cm) given the true type; landing
error is the median distance from the true-type mixture mean.

### Visual checks

Held-out rally, best single network (C memory): predicted landing density for each stroke (blue,
all types weighted by P(type)), actual landing (x), hitter (orange), and the top-3 types.

![court view](results/figures/court_view_C_memory.png)

B's stroke latents (32-d, first two principal components, held-out strokes), one shot family at a time:

![embeddings](results/figures/embeddings_B.png)

B2's learned shot vocabulary, where the 16 most used codes land:

![vq codes](results/figures/vq_codes_B2_vq.png)

## Appendix D. Best shot: rally win probability (Dec 14)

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

## Appendix E. Review desk for mel's hands-on checks

A private web page collects every human-judged check:
G1 next-shot plausibility, G2 best-shot advice, G3 spot-the-fake, G4 player profiles,
G5 tailored vs shared (blind A/B), G6 video overlays.

Answers are saved in the page's database, collection `answers`, one document per item
(`<batch>__<item>`: answer, note, flags, revealed, at). Only the owner can write.

### Files

```
review/index.html            the page (no build step)
review/batches/index.json    list of batches the page offers: [{id, file, title, check, n, done?}]
review/batches/<id>.json     one batch (schema below)
review/keys/<id>.json        truth for blind batches (G3); never uploaded to the page
scripts/review/predict_fold.py   out-of-fold predictions of the current best next-shot model for one CV fold
scripts/review/make_g1_batch.py  pick N moments from those predictions -> a G1 batch
scripts/review/score.py          pass rates (Wilson 95% CI) from the exported answers
scripts/review/pick_canary.py    the 8 canary matches (splits/canary_matches.csv)
```

### Make and load a new batch (hillclimbing)

```bash
python scripts/review/predict_fold.py --fold 0 --out results/review/fold0.npz   # ~15 min on 4 CPU threads
python scripts/review/make_g1_batch.py results/review/fold0.npz --n 40 --out review/batches/g1-<date>.json
# add it to review/batches/index.json (newest first), then republish the artifact with
# publish_files (patch mode): index.json + the new batch file. Old batches and answers stay.
```

Scoring: export the `answers` collection (Claude: `db_list` with `as_file`) and run
`python scripts/review/score.py <file>`.

### Batch schema

```
{id, check: "G1".."G6", kind: "topk"|"ab"|"realfake"|"card"|"video", title, question, help?,
 note_hint?, answers: [{v, label, key?, tone?: "yes"|"no"|"mid"}],
 pass_rule: {answer, at_least | at_most} | {blind: true},  reveal?: false,
 model, source, created, items: [...]}
```

Item fields by kind (court units: x 25..325, y 150..810, net y 480, ~2 cm per unit, turned so the
player about to hit is on the bottom half; a rotation, not a mirror):

* `topk` (G1, G2): `title, hitter, opponent, set, rally, score:[hitter, opp], stroke,
  strokes:[{n, type, by, me, hit:[x,y], land:[x,y]}], now:{me, opp, contact, height},
  preds:[{type, p, value?, label?, land:[{w, mu:[x,y], sd:[sx,sy]}]}], truth?:{type, rank, p, land},
  video?:{url, rally_start, hit, approx}`. G2 puts the advised shot(s) in `preds` with `value`.
* `ab` (G5): as topk, with `A:{preds}` and `B:{preds}` instead of `preds`. Shuffle which side is tailored and keep the key in `review/keys/`.
* `realfake` (G3): `title, strokes, end?` (whole rally; the page animates it). Truth only in `review/keys/`.
* `card` (G4): `title, image? (a file shipped with the artifact), stats:[{label, value}], text`.
* `video` (G6): `title, src (an .mp4 shipped with the artifact), start`.

Rules: dev matches only; never the 14 locked test matches or the 8 canary matches
(`make_g1_batch.py` skips the canary list by default).

## Appendix F. Playstyle climb (Dec 20)

Code: `analysis/playstyles/g4_climb.py`; scorer `score_g4` in `rallychain/eval/scorers.py` (ties
in distance now count as random, not as hits). Protocol: for each player with ≥ 2 tuning matches,
matches are split at random into two halves (100 repeats, fixed seeds); a profile is computed per
half; every feature is regressed on the half's gender, mean year and ShuttleSet22 share (pooled over
all halves, no player identity) and replaced by its residual. Re-identification compares half A
with every player's half B in z-scored Euclidean distance. The accept rule treats players as units:
paired per-player top-5 gain > 2 SE on match halves and > 1 SE on tournament-disjoint halves.

| Idea | Result (match halves; first five rows screened at 20 repeats before residualising) |
|---|---|
| Shot-family mix per hitter zone (24 to 101 features), with or without shrinkage to the tour mean | Worse (top-5 46–53%) |
| Reply mix given the incoming shot | Worse (40–46%) |
| Choice over expected, expectation from the G1 LightGBM (out of fold) | Invalid: the model learns each player from their other matches, so halves anti-correlate (r < 0) |
| Choice over expected, leave-player-out count model | Worse (48–55%) |
| Tempo (time to reply, shuttle speed by shot), base position, handedness proxies | +10.5 ± 3.8 pts raw, but mostly era and gender: +1 pt after residualising |
| Per-feature weights 1/within-player variance, learned on other players (residualised) | +1 pt alone; +4.8 ± 3.6 pts with tempo (not accepted) |
| Full Mahalanobis metric (shrunk within-player covariance) | Worse (overfits 21 training players) |

