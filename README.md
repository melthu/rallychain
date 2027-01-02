<div align="center">

# RallyChain

**Rally reconstruction and analysis for badminton from match video**

Melvin Thu

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rally-dark.gif">
  <img src="docs/figures/rally-light.gif" alt="Looping 3D view of seven shots of a badminton rally. Two players move on the court, and each shuttle path is drawn in yellow with the shot's name." width="800">
</picture>

*Shots 2 to 8 of a rally reconstructed from broadcast video. Chou Tien-chen (blue) v Momota (red), Fuzhou China Open 2019 final.*

</div>

## Overview

1. **Rally reconstruction** turns match video into a 3D rally: the shuttle's path, the players' poses, and who made each hit and when.
2. **Next shot** takes the 3D rally up to time t and predicts the next shot and its direction.
3. **Win probability** takes the same input and predicts who wins the rally.

The data is broadcast professional singles matches from [ShuttleSet and ShuttleSet22](https://github.com/wywyWang/CoachAI-Projects). Scores are against ShuttleSet's labels, using 5-fold cross-validation by match. Another 14 matches are held out for a final test.

The figures use the rally shown above. Its match was not in the training data for the predictions shown. The rackets are illustrations, not tracked.

## Rally reconstruction

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rally_reconstruction-dark.svg">
  <img src="docs/figures/rally_reconstruction-light.svg" alt="Broadcast video goes in. Each frame is read for the court, the players and the shuttle, with 3D bodies and rackets in testing. Boosted trees find the hits, each flight is fitted with gravity and drag, and a 3D rally comes out." width="100%">
</picture>

The court lines are used to calibrate the camera. Boosted trees detect each hit and which player made it. The shuttle's path between two hits is fitted with gravity and air drag to match the tracked shuttle. Each flight also has to start near the hitter, at the point where the previous one ended.

| Rally reconstruction (69 matches) | Score |
|---|---:|
| Hit F1 (within 3 frames) | 0.94 |
| Hitter accuracy | 99% |
| Shot type accuracy (18 types) | 78% |
| Median landing error | 0.51 m |

## Next shot

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/next_shot-dark.svg">
  <img src="docs/figures/next_shot-light.svg" alt="The 3D rally so far goes into three models: boosted trees, a flight transformer and a rally transformer with track attention, frame attention and feed-forward layers. Their chances are mixed, adjusted by what each player has played more or less than expected in earlier rallies of the match, and a chance for every next shot comes out: straight clear 35%, straight drop 25%, cross drop 15%, cross clear 9%." width="100%">
</picture>

The model predicts a call, meaning a shot and a direction (for example, cross smash). ShuttleSet's 18 shot types are grouped into 15 shots, and there are 3 directions. Three models are combined:

- Boosted trees, with one row per shot: positions, past flights, movement and player names.
- A flight transformer, which takes the rally as a sequence of flights and predicts the next one.
- A rally transformer, with tokens for the hitter, opponent and shuttle about every 0.1 s. It is pretrained to predict movement. The token design is from [Birdseye](https://github.com/CiroZhang/Birdseye-v2).

After each rally, the prediction is adjusted for what each player has hit so far in the match.

| Next call (52,927 strokes, 67 matches) | Log loss ↓ | Top-1 | Top-3 |
|---|---:|---:|---:|
| Baseline: how often each call follows the last shot | 2.189 | 27.1% | 58.5% |
| **RallyChain, at the hit** | **1.836** | **37.4%** | **70.4%** |
| RallyChain, 0.3 s before the hit | 1.959 | 33.1% | 65.9% |

The same task with ShuttleSet's labels as input, instead of video, gives a log loss of 1.919 at the hit.

## Win probability

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/win_probability-dark.svg">
  <img src="docs/figures/win_probability-light.svg" alt="The rally transformer of the next shot model reads the rally so far twice, once from each player's side. It is not retrained. Its tokens at time t go through its MLP, which gives 128 numbers per side. Three classifiers turn them into the chance that Chou wins the rally, and their average comes out: 59% before shot 9." width="100%">
</picture>

The model reuses the rally transformer from next shot and trains three small classifiers on its output. It is about level with our model that reads ShuttleSet's labels: log loss 0.689 against 0.688 on the same 67 matches, where a coin flip gives 0.693. The label model is still the main one, with an AUC of 0.555.

## Limitations

- A single camera gives no direct depth. It comes from the flight fit, so some shuttle paths are off, mostly in distance from the camera.
- Poses are 2D, placed upright at each player's feet. 3D bodies and rackets are being tested.
- Win probability is close to chance until the last two strokes of a rally.
- Rally start and end times come from ShuttleSet, and the prediction time is set using the known hit time.
- The pipeline does not run live.

## Code

| Location | Contents |
|---|---|
| `rallychain/`, `scripts/` | Data loading, scoring, and the models that use ShuttleSet's labels (next shot, win probability, best shot, rally simulator, playstyle) |
| `docs/figures/style/` | Scripts that draw the figures, and the style rules for new ones |
| `splits/`, `results/` | Train and test splits, and scores of every run |
| Branch [`claude/rally-reconstruction`](https://github.com/melthu/rallychain/tree/claude/rally-reconstruction), folder `reconstruction/` | Rally reconstruction |
| [PR 29](https://github.com/melthu/rallychain/pull/29) | Next shot from the 3D rally |
| [PR 33](https://github.com/melthu/rallychain/pull/33) | Win probability from the 3D rally |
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
