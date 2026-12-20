# RallyChain: Shot Prediction and Strategy for Elite Badminton from Match Video

*Working draft, updated December 20, 2026. All numbers come from development data. The locked test
set hasn't been scored.*

## Abstract

We study shot-level modelling of elite singles badminton, with the long-term aim of a system that
reads a broadcast match video and predicts, evaluates and explains the shots played. The system has
two halves: a *perception* stage that maps video to structured stroke records (hitter, contact time,
shot type, contact and landing points) and a 3D reconstruction of the rally, and a set of *game
models* that work on those records. These models predict the next shot, estimate each stroke's
contribution to winning the rally, derive shot policies, characterise player styles, and adapt to an
individual player. We train and evaluate on ShuttleSet and ShuttleSet22 (94 international matches,
about 82k strokes). We use a fixed protocol: 14 matches locked as a final test set, 8 canary
matches, and 5-fold match-level cross-validation on the remaining 72, replicated on two shuffles,
with a paired accept rule for every change. On next-shot type prediction (18 classes), a blend of a
match-memory transformer and gradient-boosted trees reaches a negative log-likelihood (NLL) of 1.299 and 48.4% top-1
accuracy, against 1.321 and 47.9% for the strongest tree baseline. In an ongoing hillclimb,
engineered features bring NLL to 1.269 (49.5% top-1). Rally-outcome prediction is much harder: a
calibrated win-probability model reaches only AUC 0.556, and most of the signal sits in the last
two strokes of a rally. A perception prototype recovers court geometry, the shuttle track and hits
from broadcast footage, and assigns shot types from geometry with 77.8% top-1 accuracy given true
hits.

## 1. Introduction

Coaches and players study opponents shot by shot, but labelled shot data is expensive to produce and
exists for only a few matches. RallyChain asks how much of a top player's decision-making can be
predicted and valued from the rally so far, and whether this can be done directly from video. We
pursue six goals:

| # | Goal | Question |
|---|---|---|
| 1 | Next shot | Given the rally so far, what type of shot comes next, and where does it land? |
| 2 | Best shot | Which shot maximises the hitter's probability of winning the rally? |
| 3 | Shot policies | Which plan over a whole rally performs best, as tested in a rally simulator? |
| 4 | Playstyles | How do the playing styles of top tour players differ, and are those differences stable? |
| 5 | Tailoring | Can goals 1 to 3 adapt to one specific player from few matches? We use a shared model with a shrunk per-player component. |
| 6 | Perception | Can broadcast video be turned into stroke records and a 3D rally reconstruction? |

## 2. Data

ShuttleSet (2018–2021) and ShuttleSet22 together contain 94 elite singles matches, about 82k strokes
after removing duplicates. All 18 annotated shot types are kept, and direction is derived from
court coordinates. Court positions are mapped to metric court space with the per-match homography.
Fields that reveal the target stroke were removed after an audit (Appendix B). For example, the
target stroke's own backhand flag raises accuracy by 0.5 points, which looks like a real gain.

## 3. System

```
 match video ──► perception ──► stroke records + 3D rally ──► game models
 (broadcast)     court, shuttle,   hitter, contact time,         1 next shot
                 players, hits     shot type, contact and        2 best shot (win probability)
                                   landing points  (x̂)           3 shot policies
                                       ▲                         4 playstyles
            ShuttleSet labels ─────────┘ gold records (x)        5 tailoring
```

Game models are trained on gold records x from ShuttleSet. Perception produces estimated records x̂
from video. The loss in game-model quality between x̂ and x is tracked as a guardrail, not used as a
training target.

**Next shot.** Every stroke is expressed in its hitter's frame of reference, so the hitter is always
on the bottom half of the court (a 180° rotation, not a mirror). Inputs are the previous strokes and
the at-contact state: both players' positions and the hit height at the moment of contact. Models
are (i) LightGBM on lagged raw fields; (ii) a causal transformer with cross-attention to a memory of
earlier rallies in the same match; and (iii) their blend. They output an 18-way softmax plus a
3-component Gaussian landing distribution for each type (Appendices B and C).

**Best shot.** V(s) is the probability that the hitter wins the rally from the state s. A shot's
value is Q = P(winner) + P(in)·(1 − E[V(s′)]). Policies are evaluated off-policy with doubly-robust
estimators (Appendix D).

## 4. Evaluation protocol

The full contract (inputs, ground truth, metric, gate and matches for every model) is maintained on
the eval board: https://claude.ai/artifact/YJQfnW9dbtnALT8Ts1BtBs.

```
 94 matches ─┬─ 14 test    locked; the loader skips them; scored once, at the very end
             ├─  8 canary  outside CV; checked after every 10 accepted changes
             └─ 72 tuning  5 folds by match, stratified by tour × year; two shuffles:
                           split A (reported numbers) and split B (must agree)
```

A change is accepted only if its paired per-fold gain in the goal's primary metric (each side
averaged over 3 seeds) is more than 2 SE and positive on at least 4 of 5 folds on split A, and more
than 1 SE on split B. Settings, gates and the run ledger are in `rallychain/eval/spec.json` and
`results/ledger.jsonl` (Appendix A).

## 5. Results

All results are on the 72 tuning matches, split A, averaged over 3 seeds. Split B agrees within 0.004
NLL.

**Table 1. Next-shot type prediction (18 classes).**

| Model | NLL ↓ | Top-1 | Top-3 | ECE |
|---|---|---|---|---|
| LightGBM, at-contact raw fields | 1.321 | 47.9% | 86.4% | 2.5% |
| Transformer + match memory | 1.345 | 46.7% | 85.0% | 2.1% |
| Blend of both (incumbent on main) | 1.299 | 48.4% | 86.6% | 1.0% |
| LightGBM + hitter-frame, rally and match-memory features (PR #8, in progress) | 1.269 | 49.5% | 87.6% | 1.8% |
| *Gate* | ≤ 1.27 | ≥ 50% | ≥ 88% | ≤ 2% |

**Table 2. Rally win probability V.**

| Model | Log loss ↓ | AUC | AUC ≥ 2 strokes from the end | ECE |
|---|---|---|---|---|
| LightGBM | 0.6894 | 0.547 | 0.531 | 0.3% |
| Trees (4-class ends-now/wins + hazard split) + regularised logistic regression (PR #11, incumbent) | 0.6879 | 0.556 | 0.537 | 0.2% |
| *Gate* | | ≥ 0.56 | | ≤ 2% |

**Other goals.** For playstyles (goal 4), a first pass over 27 players with 900+ shots finds four
style families. Shot-choice measures are stable across matches (split-half r = 0.6–0.8), while
winner and error rates are less stable (r ≈ 0.5). For perception (goal 6), the prototype tracks the
shuttle with precision 0.90 and recall 0.85 within 10 px on a labelled clip. Shot type from geometry
reaches 77.8% top-1 (74.9% with video-like noise). Hit detection was tuned on a single rally, so it
is not yet a reliable estimate. Goals 3 and 5 have scorers but no models yet.

## 6. Discussion and next steps

* **Next shot** is close to its NLL gate. Most of the remaining gain appears to come from
  match-level context, meaning what the players did earlier in the match.
* **Rally outcome** is close to a coin flip until the last two strokes. Better win-probability
  estimates probably need information that records lack, such as shuttle speed and height from video.
  Best-shot claims are therefore preliminary.
* **Perception** is the main dependency for the end goal. Its first steps are a learned hit detector
  trained on ShuttleSet frame labels, and scoring stroke F1 on the dev matches that have video.

## Reproducing

```bash
pip install -r requirements.txt     # plus torch for the neural models
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wywyWang/CoachAI-Projects ~/data/coachai-projects
export RALLYCHAIN_DATA=~/data/coachai-projects     # default location

python scripts/eval/selftest.py                                        # seconds; scorers + test lock
python scripts/eval/run.py g1 lgbm_contact --splits A B --seeds 0 1 2   # score a registered model
python scripts/eval/compare.py g1 <candidate>                          # accept rule, logged
python scripts/eval/canary_check.py g1                                 # incumbent on the 8 canary
python scripts/eval/status.py                                          # current result tables
bash analysis/playstyles/run_all.sh                                    # goal 4 case study
```

To add a model, register it as `fit_predict(table, test_fold, seed)` in
`rallychain/eval/models.py`. Unlocking the test set requires
`RALLYCHAIN_UNLOCK_TEST=final-test-run`; never set it while tuning. Everything runs on CPU.

## Code layout

```
rallychain/data.py        loader: dedupe, homography, shot names, score, hitter/opponent; test lock
rallychain/splits.py      match roles (test / canary / tune) and folds A and B
rallychain/eval/          spec.json, scorers G1-G6, model registry, ledger, accept rule
rallychain/nn/            rally tensors and neural models (transformer, match memory, autoencoder)
rallychain/value.py       win-probability state table
rallychain/{markov,hmm,lgbm_features,metrics,tasks}.py   baselines and shared metrics
scripts/eval/             run, blend, compare, canary_check, status, selftest
scripts/review/           batches for the review page (Appendix E)
analysis/playstyles/      goal 4 case study
video/                    perception prototype
splits/                   test_matches.csv (locked), canary_matches.csv, folds.csv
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

One page for every human-judged check in the success spec (board section 12, orange rows):
G1 next-shot plausibility, G2 best-shot advice, G3 spot-the-fake, G4 player profiles,
G5 tailored vs shared (blind A/B), G6 video overlays.

Live page: https://claude.ai/artifact/NEMhpS4815xGojGe6AZH2F (artifact `abed570b-0965-462c-8a77-84ae01e2c7f8`).
Answers are saved in the artifact's database, collection `answers`, one document per item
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
