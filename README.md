<div align="center">

# RallyChain

**Predicting the next shot in badminton from match video**

Melvin Thu

</div>

RallyChain reconstructs badminton rallies in 3D from broadcast video and predicts the next shot and its direction. The data is elite singles, with stroke labels from [ShuttleSet and ShuttleSet22](https://github.com/wywyWang/CoachAI-Projects).

## Rally reconstruction: video to 3D rally

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rally_reconstruction-dark.svg">
  <img src="docs/figures/rally_reconstruction-light.svg" alt="Broadcast video goes in. Each frame is read for the court, the players and the shuttle, with 3D bodies and rackets in testing. Boosted trees find the hits, each flight is fitted with gravity and drag, and a 3D rally comes out." width="100%">
</picture>

The court lines are used to calibrate the camera. Boosted trees detect each hit and which player made it. The shuttle's path between two hits is fitted with gravity and air drag to match the tracked shuttle. Because a single camera gives no depth, each flight also has to start near the hitter, at the point where the previous one ended.

Poses are still 2D, placed upright at each player's feet. 3D bodies and rackets are being tested.

## Next shot: 3D rally to next call

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/next_shot-dark.svg">
  <img src="docs/figures/next_shot-light.svg" alt="The 3D rally so far goes into three models: boosted trees, a flight transformer and a rally transformer with track attention, frame attention and feed-forward layers. Their chances are mixed, adjusted by what each player has played more or less than expected in earlier rallies of the match, and a chance for every next shot comes out: straight clear 35%, straight drop 25%, cross drop 15%, cross clear 9%." width="100%">
</picture>

The model predicts a call, meaning a shot and a direction (for example, cross smash). There are 15 shots and 3 directions. Three models are combined:

- Boosted trees, with one row per shot: positions, past flights, movement and player names.
- A flight transformer, which takes the rally as a sequence of flights and predicts the next one.
- A rally transformer, with tokens for the hitter, opponent and shuttle about every 0.1 s. It is pretrained to predict movement. The token design is from [Birdseye](https://github.com/CiroZhang/Birdseye-v2).

After each rally, the prediction is adjusted for what each player has hit so far in the match.

*Example in both figures: Momota v Chou Tien-chen, Fuzhou China Open 2019 final, which was not in the training data for this prediction. The rackets are illustrations, not tracked.*

## Results

Scores are against ShuttleSet's labels, using 5-fold cross-validation by match. Another 14 matches are held out for a final test.

| Next call (52,927 strokes, 67 matches) | Log loss ↓ | Top-1 | Top-3 |
|---|---:|---:|---:|
| Baseline: how often each call follows the last shot | 2.189 | 27.1% | 58.5% |
| **RallyChain, at the hit** | **1.836** | **37.4%** | **70.4%** |
| RallyChain, 0.3 s before the hit | 1.959 | 33.1% | 65.9% |

The same task with ShuttleSet's labels as input, instead of video, gives a log loss of 1.919 at the hit.

| Rally reconstruction (69 matches) | Score |
|---|---:|
| Hit F1 (within 3 frames) | 0.94 |
| Hitter accuracy | 99% |
| Shot type accuracy (18 types) | 78% |
| Median landing error | 0.51 m |

Limitations: rally start and end times are taken from ShuttleSet, the prediction time is set using the known hit time, and the pipeline does not run live.

## Other models

These use ShuttleSet's labels as input.

| Model | Result |
|---|---|
| Win probability | AUC 0.555. Only the last two strokes of a rally are much better than chance |
| Best shot | Estimated gain of 2.3 points in win probability, not confirmed |
| Rally simulator | Matches real rally length and shot mix. A classifier separates real from simulated with AUC 0.65 |
| Playstyle | Finds the same player in the top 5 of 28 in 57% of cases (chance is 18%) |

## Code

| Location | Contents |
|---|---|
| `rallychain/`, `scripts/` | Data loading, scoring, and the models that use ShuttleSet's labels |
| `docs/figures/style/` | Scripts for the two figures above, and the style rules for new ones |
| `splits/`, `results/` | Train and test splits, and scores of every run |
| Branch [`claude/rally-reconstruction`](https://github.com/melthu/rallychain/tree/claude/rally-reconstruction), folder `reconstruction/` | Rally reconstruction |
| [PR 29](https://github.com/melthu/rallychain/pull/29) | Next shot from the 3D rally |
| [PR 30](https://github.com/melthu/rallychain/pull/30) | Interactive 3D rally viewer |

```bash
pip install -r requirements.txt
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wywyWang/CoachAI-Projects ~/data/coachai-projects
python scripts/eval/run.py g1 lgbm_fe5_tuned --splits A --seeds 0   # one next-shot model
python scripts/eval/status.py                                       # current results
```

Match videos and the ShuttleSet data are not included.

## Built on

[ShuttleSet](https://arxiv.org/abs/2306.04948), [ShuttleSet22](https://arxiv.org/abs/2306.15664), [Birdseye](https://arxiv.org/abs/2612.20641), [WASB](https://arxiv.org/abs/2311.05237) (shuttle tracking), [YOLO11](https://docs.ultralytics.com/models/yolo11/) (players) and LightGBM.
