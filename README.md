# RallyChain: Shot prediction and strategy analysis for badminton from match video

*Working draft, December 22, 2026. All results are cross-validated on development data. The test set has not been scored.*

## Abstract

We study elite singles badminton at the level of the individual stroke. RallyChain is a two-stage system: a perception stage converts broadcast video into stroke records, and a set of game models predicts, values and simulates shots from those records. Data are the public ShuttleSet and ShuttleSet22 datasets, 94 matches and 81,939 strokes, of which 14 matches are reserved for a single final test. In 5-fold cross-validation by match, the next-shot model predicts the call a player makes (15 shots in three directions) with log loss 1.919, against 2.185 for a frequency baseline, and ranks the true call among its three most probable 66.7% of the time. Adapting the model to a player during a match improves prediction; adapting it from the player's other matches does not. The winner of a rally is hard to predict from stroke records (AUC 0.555). Playing the shot with the highest estimated win probability at a single stroke raises the estimated chance of winning the rally by 2.3 percentage points, but the gain comes mostly from shots that professionals rarely play in that state and remains unconfirmed. From video, perception recovers strokes with F1 0.67 when time, hitter and shot type must all be correct, and shot type is its main source of error.

## 1. Introduction

Badminton rallies are short sequences of discrete decisions, which makes them suited to sequence modeling. Public stroke-level annotations [1, 2] have enabled work on forecasting the next stroke [3], but annotation by hand limits analysis to matches that have been labeled. RallyChain addresses both parts of the problem: extracting strokes from ordinary broadcast video, and using them to answer questions that matter to players.

The project has six goals:

1. **Next shot.** Which shot will be played next, and in which direction?
2. **Best shot.** Which shot maximizes the probability of winning the rally?
3. **Shot policy.** Which plan over a whole rally performs best in simulation?
4. **Playstyle.** How do leading players differ, and are the differences stable?
5. **Tailoring.** Can the models adapt to one player from limited data?
6. **Perception.** Can video be converted to accurate stroke records and a 3D rally?

Goals 1, 2, 4, 5 and 6 have working models, reported below. For goal 3, the rally simulator exists but the policy itself has not been built.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/system-dark.svg">
  <img src="docs/figures/system-light.svg" alt="Diagram of the RallyChain system, from match video through perception to stroke records, a 3D rally and the game models">
</picture>

**Figure 1. System overview.** Perception fits the court, tracks the shuttle and the players' poses, and detects hits. Stroke records from video, $\hat{x}$, are scored against ShuttleSet labels, $x$. The game models currently read $x$; dashed inputs are not yet used in the reported models. Blue: ShuttleSet labels. Orange: derived from video. Gray text: not yet built.

## 2. Data

ShuttleSet [1] covers 44 matches from 2018 to 2021. ShuttleSet22 [2] contributes another 50 after removal of eight matches that appear in both. Together they contain 7,888 rallies and 43 players. Each stroke record gives the hitter, one of 18 shot types, the contact and landing points, both players' positions, and the score. Positions are mapped to court coordinates with a homography for each match. Fields that reveal the target, such as the score after the rally, are removed or corrected (Appendix A).

Matches are divided once, by match:

| Set | Matches | Use |
|---|---:|---|
| Tuning | 72 | 5-fold cross-validation; all results in this paper |
| Canary | 8 | Excluded from cross-validation; periodic check for overfitting to the tuning set |
| Test | 14 | The latest matches by date; scored once, at the end |

## 3. Methods

### 3.1 Notation

Let $h$ be everything known when a player meets the shuttle: the rally so far, both players' positions, the contact point, the score, the players' identities, and earlier rallies of the match. A *call* is a shot together with its direction. $V(h)$ is the probability that the player about to hit wins the rally, and $Q(h, a)$ is the same probability given that shot $a$ is played.

### 3.2 Perception

The shuttle is tracked with TrackNetV3 [4] and player poses with YOLO11 [5]. Gradient-boosted trees (LightGBM [6]) detect hits and the hitter from these tracks, then classify the shot type from the tracks around each hit. The landing point comes from a 3D shuttle flight with gravity and quadratic drag, fitted between consecutive hits. Rally start and end times are taken from the labels, so finding rallies in a full broadcast is not yet part of the system.

### 3.3 Next shot and tailoring

The 18 ShuttleSet types are grouped into 15 shots (Figure 3g). Direction is defined by dividing the singles court into three equal lanes: from a side lane a shot goes straight, middle or cross, and from the center lane it goes left, middle or right. The model factorizes

```math
P(\text{call} \mid h) = P(\text{shot} \mid h)\; P(\text{direction} \mid \text{shot}, h).
```

The shot model is a log-linear blend of LightGBM, CatBoost [7] and a two-layer neural network, with weights fitted on the other folds. All three read the same features: court geometry in the hitter's frame, counts over the rally, each player's earlier shots in the match, and tempo. Direction is predicted by a separate LightGBM model conditioned on the shot. A small per-player correction, regularized toward zero and learned only from earlier rallies of the same match, is then applied to both factors. Expected landing points come from a transformer with a Gaussian-mixture output.

### 3.4 Win probability and best shot

$V$ averages gradient-boosted trees with a regularized logistic regression and does not use player identities. $Q$ is a gradient-boosted model of the rally winner given the state and the shot. The recommended shot is

```math
a^*(h) = \arg\max_{a \,:\, \pi(a \mid h) \ge 0.05} Q(h, a),
```

where $\pi$ is an estimate of how often professionals play each shot in that state. This is a change to one stroke, with normal play afterwards. Since no label states which shot was best, the recommendation is evaluated with a doubly robust off-policy estimate [8] on real rallies and by simulation.

### 3.5 Rally simulator

The simulator starts from a real serve. At each stroke it draws a shot from a next-shot model and an outcome (in play, winner, out or into the net) from a rally-end model. The movement of the shuttle and players is copied from one of the ten most similar real strokes with the same shot and outcome, taken from earlier in the same match when possible.

### 3.6 Playstyle

A profile consists of 11 measures of shot choice and outcome, such as the share of back-court shots that are smashes. Gender, year and dataset are regressed out, since these three facts alone re-identify players well (Section 5.6).

## 4. Evaluation protocol

Every model is scored out of fold on the 72 tuning matches (perception: the 69 whose video has been processed). Folds are grouped by match. Split A is used for reporting and split B, a second division into folds, for confirmation. Unless noted, values are means over three seeds on split A.

A change is accepted only if its mean gain over folds exceeds two standard errors and is positive on at least four of five folds on split A, and exceeds one standard error on split B. Every run and decision is recorded in `results/ledger.jsonl`.

**Table 1. Metrics and acceptance criteria.** ECE: expected calibration error. AUC: area under the ROC curve. ARI: adjusted Rand index. Criteria marked † are proposed.

| Component | Reference | Primary metric | Criteria |
|---|---|---|---|
| Perception | ShuttleSet labels, matched within ±3 frames | Stroke F1 | Median landing error must not increase |
| Next call | Call played | Log loss | Not yet set |
| Shot type | Type played (18 classes) | Log loss | ≤ 1.27; top-1 ≥ 50%; top-3 ≥ 88%; ECE ≤ 2%; landing ≤ 2.0 m |
| Tailoring | Shot played | Log-loss gain over the shared model | Gain for ≥ 80% of players; none worse by > 0.01 |
| Win probability | Rally winner | Log loss | AUC ≥ 0.560; ECE ≤ 2% |
| Best shot | Doubly robust estimate | Gain in P(win), points | ≥ 2, with 95% interval above 0 |
| Simulator | Real rallies from the same serves | Log loss of shot and outcome | Largest statistic gap ≤ 2 points†; real-vs-simulated AUC ≤ 0.60† |
| Playstyle | Same player, other half of matches | Top-5 re-identification | ≥ 60%; split-half *r* ≥ 0.6; ARI ≥ 0.6 (under review) |

## 5. Results

**Table 2. Summary.** Baselines: next call, frequencies given the previous shot, court zone and lane; tailoring, the shared model; win probability and playstyle, chance; best shot, a random shot among those allowed. For the simulator, 0.50 would mean that simulated rallies cannot be told from real ones.

| Component | Metric | RallyChain | Baseline | Criteria |
|---|---|---:|---:|---|
| Perception | Stroke F1 ↑ | 0.67 | – | – |
| | Median landing error ↓ | 0.99 m | – | – |
| Next call | Log loss ↓ | 1.919 | 2.185 | Not yet set |
| | Top-1 / top-3 ↑ | 33.4% / 66.7% | 27.1% / 58.6% | |
| Tailoring | Log-loss gain ↑ | 0.017 | 0 | Met |
| Win probability | AUC ↑ | 0.555 | 0.500 | Not met |
| Best shot | Gain in P(win), points ↑ | +2.3 [1.4, 3.3] | −0.8 [−1.7, 0.0] | Met, but unconfirmed (Section 5.4) |
| Simulator | Real-vs-simulated AUC ↓ | 0.65 | – | Not met |
| Playstyle | Top-5 re-identification ↑ | 57% | 18% | Not met |

### 5.1 Perception

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/perception-dark.svg">
  <img src="docs/figures/perception-light.svg" alt="Perception results: one rally with labeled and video strokes, landing points, stroke F1, landing error and F1 by shot type">
</picture>

**Figure 2. Perception.** **a**, A held-out rally (Fuzhou Open 2019 final, set 1, rally 10). A stroke from video is correct if it falls within 3 frames of a labeled stroke with the same hitter and shot type. Two types are wrong, and the passive drop is one frame outside the tolerance. **b**, Landing points in the same rally; one prediction, 10 m off, is outside the drawing. **c**, Stroke F1 as each condition is added. **d**, Landing error of time-matched strokes. **e**, F1 by shot type. Panels c to e use an earlier run on 55 matches (F1 0.670); Table 3 covers all 69.

**Table 3. Perception on 69 matches (60,564 labeled strokes; split A).**

| Measure | Value |
|---|---:|
| Hit F1 (time only) | 0.927 |
| Hitter accuracy, time-matched strokes | 95.8% |
| Shot-type accuracy, time-matched strokes | 73.7% |
| **Stroke F1 (time, hitter and type)** | **0.666** |
| Median landing error | 0.99 m |

Hits and hitters are recovered reliably; shot type accounts for most of the loss. Clears, lifts and net shots are recognized well, while half smashes, drives and defensive return drives are not. A next-shot model trained and evaluated on video strokes reaches log loss 1.459, against 1.285 on ShuttleSet labels for the same 52 matches (18 types). About 0.04 of this difference comes from fields that video does not yet provide, and the rest from perception errors. The game models below are therefore trained on ShuttleSet labels.

### 5.2 Next shot

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/next_shot-dark.svg">
  <img src="docs/figures/next_shot-light.svg" alt="Next-shot prediction for one stroke: shot and direction probabilities, the resulting call probabilities, log loss, direction lanes and shot classes">
</picture>

**Figure 3. Next-shot prediction.** **a**, A held-out stroke: Ratchanok Intanon smashes and Wang Zhi Yi replies (Malaysia Open 2022 semifinal, set 2, rally 16, stroke 8). **b** to **d**, Predicted shot, direction and call; blue marks what was played. **e**, Log loss for this stroke and the means over 56,652 strokes. **f**, Direction from contact and landing lanes (schematic); services go to the T (T), middle (M) or wide (W). **g**, The 15 shots and the ShuttleSet types they contain. Services open the rally, so they are never a prediction target.

**Table 4. Next call.** Each model row changes the row above it. Log loss is the sum of its shot and direction parts, up to rounding.

| Model | Log loss ↓ | Shot | Direction | Top-1 | Top-3 | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Frequencies given previous shot | 2.241 | 1.330 | 0.911 | 25.1% | 55.5% | 0.4% |
| Frequencies given previous shot, zone and lane | 2.185 | 1.290 | 0.894 | 27.1% | 58.6% | 0.8% |
| Adapted LightGBM + transformer; direction from landing density | 2.021 | 1.105 | 0.917 | 29.8% | 63.2% | 1.6% |
| Separate direction model | 1.937 | 1.105 | 0.832 | 32.8% | 66.3% | 0.7% |
| Larger direction model, adapted within the match | 1.925 | 1.105 | 0.821 | 33.4% | 66.7% | 0.5% |
| Neural network added to the shot blend | 1.921 | 1.100 | 0.821 | 33.4% | 66.8% | 0.6% |
| **CatBoost in place of the transformer** | **1.919** | **1.098** | **0.821** | **33.4%** | **66.7%** | **0.7%** |

The shot is predicted correctly 54.0% of the time, and given the correct shot, the direction 60.8% of the time. The model improves on the baseline more for the shot (1.290 to 1.098) than for the direction (0.894 to 0.821). Split B gives 1.921.

**Table 5. Shot type (18 classes; 56,662 strokes).**

| Model | Log loss ↓ | Top-1 | Top-3 | ECE |
|---|---:|---:|---:|---:|
| LightGBM, raw fields | 1.321 | 47.8% | 86.4% | 2.5% |
| Transformer with match memory | 1.327 | 46.9% | 85.5% | 2.5% |
| LightGBM + court geometry, rally counts, match memory | 1.269 | 49.5% | 87.6% | 1.8% |
| + tempo | 1.258 | 50.1% | 87.8% | 1.6% |
| + extended match memory | 1.246 | 50.4% | 88.3% | 1.5% |
| + tuning | 1.240 | 50.6% | 88.4% | 1.1% |
| + within-match adaptation | 1.222 | 51.1% | 88.8% | 1.2% |
| **LightGBM + CatBoost + neural network, adapted** | **1.212** | **51.3%** | **89.0%** | **1.0%** |

The final model meets the log-loss, top-1, top-3 and calibration criteria. Median landing error, measured from the full prediction with the preceding blend, is 1.98 m, within the 2.0 m criterion. Most of the improvement comes from features of the current match and tempo rather than from model architecture.

### 5.3 Tailoring to a player

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/tailor-dark.svg">
  <img src="docs/figures/tailor-light.svg" alt="Tailoring results: one stroke by An Se Young, predictions before and after tailoring, and gains by rally and by player">
</picture>

**Figure 4. Tailoring.** **a**, A held-out stroke (An Se Young v Akane Yamaguchi, Uber Cup 2022 semifinal, rally 111 of the match). **b**, An's replies to Yamaguchi's earlier clears, against those the shared model expected. **c**, Predictions before and after tailoring; An played a clear. **d**, Log loss for this stroke, among the largest 1% of gains, and for all strokes. **e**, Mean gain by rally of the match. **f**, Mean gain for the 10 players with at least five tuning matches.

**Table 6. Log-loss gain from tailoring (18 types; 10 players).**

| Correction learned from | Mean gain ↑ | Players gaining | Largest loss |
|---|---:|---:|---:|
| The player's other matches | −0.0005 | 37% | 0.002 |
| Earlier rallies of this match | +0.0143 | 93% | 0.000 |
| **Same, by previous shot, with recent rallies weighted more** | **+0.0173** | **93%** | **0.000** |

The gain is zero in the first rally and grows through the match. A player's other matches do not help, even when eight are available. The tendencies that improve prediction are therefore specific to the match, and may reflect the opponent and tactics as much as the player. The base model here is an earlier shared model; the adaptation is included in the models of Section 5.2.

### 5.4 Win probability and best shot

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/win_probability-dark.svg">
  <img src="docs/figures/win_probability-light.svg" alt="Win probability results: one rally stroke by stroke, log loss, calibration, and AUC by strokes left in the rally">
</picture>

**Figure 5. Win probability.** **a**, **b**, A held-out rally won by Anthony Sinisuka Ginting against Anders Antonsen (Indonesia Masters 2020 final, set 3, rally 15). **c**, Log loss for the last stroke and the mean over 62,552 strokes. **d**, Predicted probability against the share of rallies won, in ten equal groups. **e**, AUC by the number of strokes left in the rally.

**Table 7. Win probability.**

| Model | Log loss ↓ | AUC ↑ | ECE |
|---|---:|---:|---:|
| Constant 50% | 0.693 | 0.500 | – |
| LightGBM | 0.689 | 0.547 | 0.3% |
| **Trees + logistic regression** | **0.688** | **0.555** | **0.2%** |

The probabilities are well calibrated but carry little information until the last two strokes: AUC is 0.70 on the last stroke, 0.60 on the one before, and 0.52 to 0.55 earlier. The AUC criterion of 0.560 is narrowly missed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/best_shot-dark.svg">
  <img src="docs/figures/best_shot-light.svg" alt="Best-shot results: one stroke with options and win probabilities, estimated gains, and how often each shot is recommended">
</picture>

**Figure 6. Best shot.** **a**, A held-out stroke (An Se Young v Akane Yamaguchi, All England 2022 final, set 1, rally 22, stroke 7). **b**, How likely professionals are to play each shot here. **c**, Estimated win probability after each shot. **d**, Estimated gain with 95% intervals (bootstrap over matches): on real rallies, a doubly robust estimate; in simulated rallies, the recommended shot is played once in 2,500 real states. **e**, Shot shares under the recommendation and in professional play.

The recommended shot gains 2.3 percentage points (95% interval 1.4 to 3.3) on real rallies and 2.8 (1.5 to 4.1) in simulation, while a random allowed shot gains nothing. We nevertheless regard the result as unconfirmed, for three reasons:

* **It depends on uncommon choices.** Restricted to shots that professionals play at least 20% of the time in that state, the simulated gain falls to 0.7 (−0.5 to 1.7).
* **It favors attack heavily.** Pushes and smashes make up 34% and 32% of recommendations, against 7% and 8% of professional play.
* **Shuttle height and speed are not observed.** The model cannot tell whether an attacking shot was feasible. The simulator shares this limitation, so the two estimates are not independent.

### 5.5 Rally simulator

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sim-dark.svg">
  <img src="docs/figures/sim-light.svg" alt="Simulator results: a real and a simulated rally from the same serve, rally-end prediction, rally length, shot shares and the real-versus-simulated classifier">
</picture>

**Figure 7. Rally simulator.** **a**, A held-out rally (Kento Momota v Viktor Axelsen, Malaysia Masters 2020 final, set 2, rally 6) and a simulation from the same serve. **b**, Rally-end prediction for the last real stroke, and log loss over 61,102 strokes. **c**, Rally length. **d**, The nine most frequent shots. **e**, Scores from a classifier trained to separate real from simulated rallies.

**Table 8. Real and simulated rallies.**

| Measure | Real | Simulated |
|---|---:|---:|
| Mean rally length, strokes | 10.8 | 10.8 |
| Rallies ending in an error | 65.5% | 66.1% |
| Largest gap in any shot type's share | – | 0.8 points |
| Real-vs-simulated AUC, split A / split B | – | 0.648 / 0.645 |

Aggregate statistics agree within 1.4 points, inside the proposed limit of 2. A classifier still separates the two sets with AUC 0.65, above the proposed limit of 0.60, mainly from footwork and timing. The rally-end model has log loss 0.357, against 0.369 for average rates by shot. Policy results from the simulator should be read with this in mind.

### 5.6 Playstyle

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/playstyle-dark.svg">
  <img src="docs/figures/playstyle-light.svg" alt="Playstyle results: one player's profile from two halves of their matches, distances to other players, and re-identification by player">
</picture>

**Figure 8. Playstyle profiles.** **a**, Profiles from two halves of Jonatan Christie's seven matches. **b**, Distance from Christie's first half to every player's second half. **c**, Share of 100 random splits in which each player is found in the top five. **d**, Mean scores over 28 players.

**Table 9. Playstyle profiles (28 players with at least two tuning matches).**

| Profile | Top-5 re-identification ↑ | Split-half *r* ↑ | ARI ↑ |
|---|---:|---:|---:|
| Control: gender, year and dataset only | 68.3% | 0.72 | 0.61 |
| **11 measures, control variables removed** | **56.8%** | **0.27** | **0.05** |
| + tempo and position, weighted, control variables removed | 61.6% | 0.29 | 0.16 |

The control row contains no information about play, yet it scores above every criterion. The criteria are therefore under review, and all profiles are scored after the control variables have been removed. The adjusted profile identifies players well above chance (18%), but its individual measures and the style groups derived from them are not stable. The extended profile in the last row is not accepted, because its gain of 4.8 ± 3.6 points (standard error) is within noise.

## 6. Limitations

* **Unobserved shuttle flight.** ShuttleSet labels do not record the shuttle's speed, and record height only coarsely. This probably limits both win probability and best shot.
* **Observational data.** Best-shot estimates adjust only for the recorded state. Professionals choose attacking shots partly for reasons the data do not contain.
* **Small samples per player.** Most players have two to four tuning matches, which limits playstyle and tailoring.
* **Population.** All matches are elite singles from 2018 to 2022. Results may not transfer to doubles or to amateur play.
* **Perception.** Rally boundaries come from the labels, and game models lose accuracy on video strokes.
* **Repeated tuning.** Many models were compared on the same 72 matches. The acceptance rule and canary matches reduce the resulting bias but do not remove it. The test set is reserved for this reason.

## 7. Conclusion

Stroke records support useful prediction of the next shot, especially when a model adapts within the match. They carry little information about who will win a rally until its final strokes, which limits any recommendation built on them. Both findings point to the same next step: more accurate perception, in particular of shot type and of shuttle height and speed. These would allow the best-shot result to be tested properly and a shot policy to be built. The final models will be retrained on all 80 development matches and scored once on the 14 test matches.

## Reproducing the results

```bash
pip install -r requirements.txt     # neural models also need torch; the final blend needs catboost
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wywyWang/CoachAI-Projects ~/data/coachai-projects

python scripts/eval/selftest.py                                         # checks scorers and the test lock
python scripts/eval/run.py g1 lgbm_fe5_tuned --splits A B --seeds 0 1 2 # next shot, one model
python scripts/eval/run.py g2 value_ens_lr001 --splits A B --seeds 0 1 2 # win probability
python scripts/eval/best_shot_overlap.py                                # best shot, real rallies
python scripts/sim/eval_sim.py --config match_caltr --split A --seed 0  # rally simulator
python scripts/sim/best_shot_sim.py --config match_caltr                # best shot, simulated rallies
python scripts/eval/compare.py g1 <candidate>                           # acceptance rule
python scripts/eval/status.py                                           # current results
```

Set `RALLYCHAIN_DATA` if the data are stored elsewhere. The loader excludes test matches unless they are explicitly unlocked. The perception pipeline of Section 5.1 and the experiment on video strokes are on development branches and have not been merged; `video/` holds an earlier prototype.

| Path | Contents |
|---|---|
| `rallychain/` | Data loading, features, models, simulator and tailoring |
| `rallychain/eval/` | Metrics, criteria (`spec.json`), run ledger and acceptance rule |
| `scripts/` | Training, evaluation and figure scripts |
| `analysis/playstyles/` | Playstyle profiles |
| `splits/` | Tuning folds, canary matches and test matches |
| `results/` | Run ledger, tables and figures |

## References

1. W.-Y. Wang, Y.-C. Huang, T.-U. Ik, W.-C. Peng. ShuttleSet: A human-annotated stroke-level singles dataset for badminton tactical analysis. *KDD*, 2023. [arXiv:2306.04948](https://arxiv.org/abs/2306.04948)
2. W.-Y. Wang, W.-W. Du, W.-C. Peng, T.-U. Ik. Benchmarking stroke forecasting with stroke-level badminton dataset. *IJCAI*, Demo Track, 2024. [arXiv:2306.15664](https://arxiv.org/abs/2306.15664)
3. W.-Y. Wang, H.-H. Shuai, K.-S. Chang, W.-C. Peng. ShuttleNet: Position-aware fusion of rally progress and player styles for stroke forecasting in badminton. *AAAI*, 2022. [arXiv:2112.01044](https://arxiv.org/abs/2112.01044)
4. Y.-J. Chen, Y.-S. Wang. TrackNetV3: Enhancing shuttlecock tracking with augmentations and trajectory rectification. *ACM Multimedia Asia*, 2023. [doi:10.1145/3595916.3626370](https://doi.org/10.1145/3595916.3626370)
5. G. Jocher, J. Qiu. Ultralytics YOLO11. Software, 2024. [docs.ultralytics.com](https://docs.ultralytics.com/models/yolo11/)
6. G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, T.-Y. Liu. LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 2017.
7. L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, A. Gulin. CatBoost: Unbiased boosting with categorical features. *NeurIPS*, 2018. [arXiv:1706.09516](https://arxiv.org/abs/1706.09516)
8. M. Dudík, J. Langford, L. Li. Doubly robust policy evaluation and learning. *ICML*, 2011. [arXiv:1103.4601](https://arxiv.org/abs/1103.4601)

---

## Appendix A. Leakage audit

The table lists the ShuttleSet fields that would reveal the target, and how each is handled in `rallychain/data.py`.

| Field | Problem | Treatment |
|---|---|---|
| `player` (A/B) | Player A won 93 of the 94 matches | Replaced by player names |
| `roundscore_A`, `roundscore_B` | Score after the rally, which reveals its winner | Replaced by the score before the rally, from the hitter's side |
| `win_reason`, `lose_reason`, `getpoint_player` | Rally outcome | Used only as labels |
| `server` = 3 | Marks the last stroke of a rally | Removed |
| Landing point of the target stroke | Result of the shot being predicted | Not an input |
| `backhand`, `aroundhead` of the target stroke | Describes how the predicted shot is struck | Not an input |
| `flaw` | Annotator's judgment in hindsight | Past strokes only for the next shot; excluded from win probability |
| `time`, `frame_num` | Absolute video clock | Used only as time between contacts, up to the current one |

Predictions are made at the moment of contact, so the positions of both players and the height of the contact point are known. Adding the target stroke's `backhand` and `aroundhead` flags raises LightGBM's top-1 accuracy from 47.7% to 48.2%, which shows how a small leak can resemble a real improvement.

## Appendix B. Earlier baselines

These results use an earlier division of all 80 development matches into five folds (62,209 strokes, 18 types). They are not directly comparable with Section 5.

| Model | Log loss ↓ | Top-1 | Top-3 | ECE |
|---|---:|---:|---:|---:|
| Most common shot | 2.373 | 19.5% | 48.6% | 0.0% |
| Markov chain, order 1 | 1.476 | 42.7% | 81.5% | 0.9% |
| Markov chain, order 2 | 1.476 | 43.3% | 81.7% | 0.8% |
| Hidden Markov model, 16 states | 1.501 | 42.9% | 80.4% | 1.3% |
| LightGBM, raw fields at contact | 1.323 | 47.7% | 86.4% | 3.2% |
| Transformer | 1.332 | 46.3% | 85.3% | 1.6% |
| Transformer + player embeddings | 1.338 | 46.9% | 85.7% | 2.1% |
| Transformer + match memory | 1.322 | 47.2% | 85.6% | 1.8% |
| Transformer + match memory, blended with LightGBM | 1.293 | 48.6% | 86.8% | 1.1% |

Transformer rows average the predictions of three seeds. Pretraining the stroke encoder as an autoencoder did not improve prediction (45.7% top-1 with pretraining, 45.9% without; one seed).

## Appendix C. Shot value by situation

The table gives the probability of winning the rally after each shot, adjusted for the recorded situation with a doubly robust estimator. It uses the same earlier folds as Appendix B. Brackets are 95% intervals from a bootstrap over matches.

| Situation (strokes) | Shot (share) | P(win), % |
|---|---|---:|
| Back court, overhead (18,400) | Smash (23%) | 54.1 [51.2, 56.8] |
| | Half smash (16%) | 51.3 [48.3, 54.4] |
| | Drop (24%) | 50.2 [47.8, 52.5] |
| | Passive drop (9%) | 46.6 [42.6, 49.8] |
| | Clear (29%) | 46.5 [45.0, 47.9] |
| Front court, above the net (1,500) | Net kill (48%) | 70.7 [64.6, 77.2] |
| | Net (25%) | 57.7 [50.4, 64.6] |
| Front court, below the net (23,900) | Lift (41%) | 48.8 [47.2, 50.6] |
| | Push (14%) | 48.2 [44.9, 51.4] |
| | Net (39%) | 47.3 [46.4, 48.2] |
| Returning a smash or half smash (6,100) | Defensive return drive (8%) | 46.5 [38.9, 54.2] |
| | Short return (84%) | 46.2 [44.7, 47.8] |
| | Long return (7%) | 41.3 [31.2, 49.8] |

From the back court, a smash is worth about 8 points more than a clear and 4 more than a drop. Below the net in the front court, the three main options are within about 1.5 points of one another. The limitations of Section 5.4 apply here too: attacking shots may be favored because they are chosen when the shuttle is easier to attack.
