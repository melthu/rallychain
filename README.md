<div align="center">

# RallyChain

**Predicting the next shot in badminton from match video**

Melvin Thu

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/architecture-dark.svg">
  <img src="docs/figures/architecture-light.svg" alt="Two panels. Perception: broadcast video goes in, court, players and shuttle are read, hits are found, flights are fitted with physics, and a 3D rally comes out. Next shot: the 3D rally up to time t goes in, three models are combined, and a chance for every next call comes out." width="100%">
</picture>

<sub>One real rally: Kento Momota v Viktor Axelsen, Malaysia Masters 2020 final, set 1, rally 13. The forecast is for stroke 8, made by models that never saw this match. The rackets are sketched in, larger than real.</sub>

</div>

RallyChain watches a badminton match and says what is coming next. From one broadcast camera it rebuilds the rally in 3D: where the shuttle is, where the players are, when each hit happens and who hits it. From the rally so far it then gives a chance for every shot the hitter could play, and for the direction of that shot.

The project covers elite singles. It is trained and checked on [ShuttleSet and ShuttleSet22](https://github.com/wywyWang/CoachAI-Projects), which label every stroke of 94 professional matches.

## Why it is hard

One camera cannot see depth. A shuttle that lines up perfectly with the picture can still be metres away in 3D, and no public badminton dataset gives the true 3D position to learn from. The next shot is hard for a different reason: good players hide it, and from the same position they really do play different shots. So the model gives chances, not a single answer.

## How it works

### Perception: video to 3D rally

1. **Read the video.** The court lines give the camera's position, so every pixel becomes a line of sight across the court. YOLO11s-pose finds both players and their joints. WASB, a small network made for sports balls, finds the shuttle in each frame.
2. **Find the hits.** Boosted trees look at the shuttle's path and the players' arms around each frame, and give the chance that the near or the far player is hitting. The peaks are the hits. They cut the rally into flights, one per stroke.
3. **Fit the flight.** Each flight is a curve set by six numbers: where the shuttle starts and its starting velocity. Gravity and air drag do the rest (terminal speed 6.7 m/s). The fit picks the curve that best matches the tracked shuttle when seen through the camera. Physics alone leaves the depth loose, so three more facts pin it down:
   - each flight starts where the last one ended
   - the shuttle is hit near the hitter, whose feet are on the floor, or were just before a jump
   - a shuttle that crosses the net passes above it, and the last one ends in the net or on the floor

The result is the 3D rally. A small model also names each stroke from it and the tracks (smash, drop, lift and so on), which lets us compare with ShuttleSet's shot names.

### Next shot: 3D rally to next call

A **call** is a shot plus a direction, such as "cross smash". Time *t* is the moment of the forecast. The model uses only the strokes and movement before *t*. Three models read them in different ways:

- **Rally transformer.** Reads the whole rally in steps of 0.1 s. Each step has three tokens: the hitter, the opponent and the shuttle. A player token holds the feet, their speed and 13 joints. The shuttle token holds its 3D position and speed, the camera's line of sight to it, and the last finished flight. Two blocks alternate *track attention*, where each token looks back over its own past, and *frame attention*, where the three tokens of one moment look at each other. The network first learns only movement: where joints and shuttle will be up to 1 s later. Then it learns the call. The token design follows [Birdseye](https://github.com/CiroZhang/Birdseye-v2).
- **Flight transformer.** Reads the rally as a list of flights, with both players' movement in the last half second before each hit. It predicts the next flight itself (how steep, how fast, which way), and then names the shot that flight would be.
- **Boosted trees.** Read one row of features per stroke: positions, the last flights, movement, the players' names and what they have played so far. This is the simplest of the three and still one of the strongest.

Each model gives the chance of every shot, and the chance of every direction if that shot is played. The three are blended, with weights chosen on other matches, and the two parts are multiplied:

```math
P(\text{call}) = P(\text{shot}) \times P(\text{direction} \mid \text{shot})
```

In the drawing, a smash gets 57%, and 70% of smashes from there go straight, so "straight smash" gets 40%. Axelsen played a cross half smash, the model's fourth choice at 10%.

<details>
<summary>The 15 shots and three directions</summary>

<br>

ShuttleSet has 18 shot types. Types a player would prepare for in the same way are counted as one shot:

| Shot | ShuttleSet types |
|---|---|
| Net | net, cross net |
| Drop | drop, passive drop |
| Drive | drive, driven flight |
| The other 12 | smash, half smash, clear, lift, push, net kill, back-court drive, defensive return drive, short return, long return, short service, long service |

The singles court is cut lengthwise into three equal lanes. From a side lane a shot goes straight, middle or cross. From the center lane it goes left, middle or right.

</details>

### Planned

These parts are marked "planned" in the drawing and do not run yet:

- **Rackets.** A detector for the racket in each player's hand. It shows where the shuttle can be hit, which is the largest source of depth error today.
- **3D pose.** Today each player is a flat, upright cutout placed at their feet. SAM 3D Body will replace it.
- **Video cut at *t*.** Today the whole video is processed first and everything after *t* is then left out. The next step is to stop the video itself at *t*, as in live use.

## How it is checked

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/checks-dark.svg">
  <img src="docs/figures/checks-light.svg" alt="Four checks against ShuttleSet labels: hits F1 0.94 with the right player 99% of the time; landing 0.51 m median miss and 78% within 1 m; next call log loss 1.85 against 2.19 for the baseline; and 1.97 when the forecast is made 0.3 s before the hit." width="100%">
</picture>

<sub>Left two panels: the rally above, stroke by stroke, with results over all matches underneath. The rally was drawn with a slightly older build than the one scored.</sub>

Every score is against ShuttleSet's labels, on matches the models did not train on. Matches are split once:

| Set | Matches | Use |
|---|---:|---|
| Tuning | 72 | Five-fold cross-validation by match. All results here |
| Canary | 8 | Left out, to notice overfitting to the tuning matches |
| Test | 14 | The latest matches. Locked, to be scored once at the end |

**Perception**

| | Result | Scored on |
|---|---:|---|
| Hits found at the right time, F1 | 0.943 | 69 matches |
| Right player, when the hit is found | 99.2% | 69 matches |
| Right shot type, when the hit is found (18 types) | 78.0% | 69 matches |
| Time, player and shot type all right, F1 | 0.732 | 69 matches |
| Landing spot, median miss | 0.51 m | 46 matches |
| Landing spot within 1 m | 77.8% | 46 matches |

A hit counts as found within 3 frames of the label. Landing is scored on the 46 matches that played no part in choosing the flight fit's settings. Shuttle height, pose and depth in mid-flight have no labels, so they are only checked by eye.

**Next call from the 3D rally** (52,927 strokes, 67 matches)

| | Log loss ↓ | Shot part | Direction part | Top call right | In top three |
|---|---:|---:|---:|---:|---:|
| Baseline: how often each call follows the last shot, from that spot | 2.189 | 1.297 | 0.892 | 27.1% | 58.5% |
| Best model on ShuttleSet's hand labels | 1.919 | | | | |
| **RallyChain from video, at the hit** | **1.854** | **1.076** | **0.778** | **36.7%** | **69.7%** |
| RallyChain from video, 0.3 s before the hit | 1.974 | 1.155 | 0.819 | 32.8% | 65.0% |

Log loss is the main score. It is low when the model gave a high chance to what was really played, and it punishes being sure and wrong. The chances can be taken at face value: they are off by 0.5 points on average.

The model on video beats the one on hand labels by 0.065 (95% interval 0.041 to 0.087), and in 59 of 67 matches. The hand labels say where each stroke was played. The video also shows how the players are moving before it, and without movement and pose the lead is gone.

**What these numbers do not show**

- Rally start and end times come from ShuttleSet. Finding rallies in a full broadcast is not built.
- The forecast moment is set from the known hit time. Live, nobody says when the hit will come. Hiding it from the rally transformer costs little (1.857 instead of 1.854), but the other two models still rely on it.
- The next-call result is from one division of the matches into folds and one training run of the rally transformer.
- All matches are elite singles from 2018 to 2022, filmed mostly from the usual broadcast angle.

## Other models

These answer other questions about a match. They still read ShuttleSet's hand labels, not the 3D rally.

| Question | Model | Result |
|---|---|---|
| Does it help to adapt to one player? | Small correction learned during the match | Yes, for 93% of players. Learning from their other matches does not help |
| Who will win this rally? | Boosted trees + logistic regression | Barely predictable: AUC 0.555, where 0.5 is a coin flip |
| Which shot is best here? | Win chance after each shot | +2.3 points of win chance, not yet confirmed |
| Can we simulate a rally? | Simulator built from real strokes | Right length and shot mix, but a classifier tells it from real rallies (AUC 0.65) |
| Do players have a stable style? | 11 measures of shot choice | Partly: 57% found again in the top five, against 18% by chance |

<details>
<summary>Adapting to one player</summary>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/tailor-dark.svg">
  <img src="docs/figures/tailor-light.svg" alt="Tailoring results: one stroke by An Se Young, predictions before and after tailoring, and gains by rally and by player">
</picture>

The shared model is corrected a little after each rally, separately for each player and previous shot, with recent rallies counting more. Over the 10 players with at least five tuning matches, log loss on the 18 types improves by 0.017. The gain is zero in the first rally and grows through the match. A player's other matches do not help, even when eight are available, so what the model picks up may be the opponent and the day's tactics as much as the player.

</details>

<details>
<summary>Win chance and best shot</summary>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/win_probability-dark.svg">
  <img src="docs/figures/win_probability-light.svg" alt="Win probability results: one rally stroke by stroke, log loss, calibration, and AUC by strokes left in the rally">
</picture>

The win chances are well calibrated (0.2% error) but say little until the end: AUC is 0.70 on the last stroke, 0.60 on the one before, and 0.52 to 0.55 earlier.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/best_shot-dark.svg">
  <img src="docs/figures/best_shot-light.svg" alt="Best-shot results: one stroke with options and win probabilities, estimated gains, and how often each shot is recommended">
</picture>

The best shot is the one with the highest estimated win chance, among shots professionals play at least 5% of the time in that situation. Playing it once and then playing on as normal is worth +2.3 points on real rallies (95% interval 1.4 to 3.3, doubly robust estimate) and +2.8 in simulation (1.5 to 4.1). We do not count this as confirmed:

- Most of it comes from uncommon shots. Among shots professionals play at least 20% of the time, the simulated gain is 0.7 (−0.5 to 1.7).
- It recommends pushes and smashes far more often than professionals play them (34% and 32%, against 7% and 8%).
- The labels do not say how high or fast the shuttle comes, so the model cannot tell when an attack was possible.

Chance of winning the rally after each shot, adjusted for the recorded situation. These come from an earlier division of the 80 non-test matches. Brackets are 95% intervals.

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

</details>

<details>
<summary>Rally simulator</summary>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sim-dark.svg">
  <img src="docs/figures/sim-light.svg" alt="Simulator results: a real and a simulated rally from the same serve, rally-end prediction, rally length, shot shares and the real-versus-simulated classifier">
</picture>

A simulated rally starts from a real service. At each stroke it draws a shot, then an outcome (in play, winner, out or net), and copies the movement from one of the ten most similar real strokes. Real and simulated rallies both average 10.8 strokes, and 65.5% and 66.1% end in an error. The classifier that tells them apart does so mainly from footwork and timing.

</details>

<details>
<summary>Playstyle</summary>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/playstyle-dark.svg">
  <img src="docs/figures/playstyle-light.svg" alt="Playstyle results: one player's profile from two halves of their matches, distances to other players, and re-identification by player">
</picture>

A profile is 11 measures of shot choice and outcome, such as the share of back-court shots that are smashes. A player's matches are split in half, and the profile from one half is used to find the same player in the other, over 28 players. Gender, year and dataset are removed first, because those three facts alone find players 68% of the time. After that the profile still works well above chance, but its single measures are not stable from one half to the other.

</details>

<details>
<summary>Label fields that give away the answer</summary>

<br>

Some ShuttleSet fields reveal what the models are asked to predict. `rallychain/data.py` handles each one:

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

</details>

## Layout

The code that turns video into the 3D rally and the next-shot models that read it are still on development branches. The main branch holds the scoring, the splits and the models that read ShuttleSet's labels.

```
main
  rallychain/             data loading, features and models
    data.py                 loads ShuttleSet, removes fields that give away the answer
    calls.py                the 15 shots and three directions
    splits.py               tuning folds, canary and test matches (test stays locked)
    eval/                   scores, pass marks (spec.json), run ledger, accept rule
    nn/                     transformers on the hand labels
    tailor/                 adapting to one player
    sim/                    rally simulator
  scripts/
    eval/                   train and score a model, compare two, print the current results
    sim/, g5/               simulator and player-adaptation runs
  analysis/playstyles/    playstyle profiles
  splits/                 which match is in which set
  results/                every scored run (ledger.jsonl), tables
  video/                  first video prototype, replaced by perception/

branch claude/perception-hillclimb
  perception/             video to 3D rally
    camera.py, court2.py    court lines to camera
    strokes.py              hit detector, shot types, player names
    physics.py, flight3d.py flight with gravity and drag, fitted to the tracks
    rally3d.py              puts the whole 3D rally together

pull request #29
  rallychain/flight/      next shot from the 3D rally
    rally_net.py            rally transformer
    model.py                flight transformer
  scripts/eval/           rally_next.py, flight_next.py, call_pool.py (blends the three)

pull request #30
  viewer/                 interactive 3D rally viewer
```

## Reproduce

```bash
pip install -r requirements.txt     # neural models also need torch; the label model's final blend needs catboost
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wywyWang/CoachAI-Projects ~/data/coachai-projects

python scripts/eval/selftest.py                                         # checks the scores and the test lock
python scripts/eval/run.py g1 lgbm_fe5_tuned --splits A B --seeds 0 1 2 # next shot from labels, one model
python scripts/eval/run.py g2 value_ens_lr001 --splits A B --seeds 0 1 2 # win chance
python scripts/eval/best_shot_overlap.py                                # best shot, real rallies
python scripts/sim/eval_sim.py --config match_caltr --split A --seed 0  # rally simulator
python scripts/sim/best_shot_sim.py --config match_caltr                # best shot, simulated rallies
python scripts/eval/status.py                                           # current results
```

Set `RALLYCHAIN_DATA` if the data are stored elsewhere. These commands cover the models that read labels. The video results also need the match videos, which are not included.

A new model replaces the old one only if it is better by more than two standard errors, on at least four of five folds, and again on a second division of the matches (`scripts/eval/compare.py`). The next-call models from video have so far been compared on the first division only.

## Data

No videos, video frames or labels are redistributed here. The labels come from ShuttleSet (44 matches, 2018 to 2021) and ShuttleSet22 (50 more after removing duplicates): 7,888 rallies, 81,939 strokes and 43 players. Use them under their own terms.

## Built on

- **ShuttleSet.** W.-Y. Wang et al. *KDD*, 2023. [arXiv:2306.04948](https://arxiv.org/abs/2306.04948)
- **ShuttleSet22.** W.-Y. Wang et al. *IJCAI* Demo Track, 2024. [arXiv:2306.15664](https://arxiv.org/abs/2306.15664)
- **Birdseye**, for the token design and the idea of a full 3D rally. C. Zhang, 2026. [arXiv:2612.20641](https://arxiv.org/abs/2612.20641)
- **WASB**, shuttle tracking. S. Tarashima et al. *BMVC*, 2023. [arXiv:2311.05237](https://arxiv.org/abs/2311.05237)
- **TrackNetV3**, the first version's shuttle tracker. Y.-J. Chen, Y.-S. Wang. *ACM Multimedia Asia*, 2023. [doi:10.1145/3595916.3626370](https://doi.org/10.1145/3595916.3626370)
- **YOLO11**, players and joints. G. Jocher, J. Qiu, 2024. [docs.ultralytics.com](https://docs.ultralytics.com/models/yolo11/)
- **LightGBM.** G. Ke et al. *NeurIPS*, 2017. **CatBoost.** L. Prokhorenkova et al. *NeurIPS*, 2018. [arXiv:1706.09516](https://arxiv.org/abs/1706.09516)
- **Doubly robust estimates.** M. Dudík, J. Langford, L. Li. *ICML*, 2011. [arXiv:1103.4601](https://arxiv.org/abs/1103.4601)
