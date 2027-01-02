<div align="center">

# RallyChain

**Rally reconstruction and analysis for badminton from match video**

Melvin Thu

<img src="docs/figures/rally.webp" alt="Looping 3D view of seven shots of a badminton rally. Two players move on the court, and each shuttle path is drawn in yellow and labeled with its shot and direction, such as cross clear or straight drop." width="100%">

*Shots 2 to 8 of a rally reconstructed from broadcast video, labeled with the shot and direction played. Chou Tien-chen (blue) v Momota (red), Fuzhou China Open 2019 final.*

</div>

## Overview

1. **Rally reconstruction** turns match video into a 3D rally: the shuttle's path, the players' poses, and who made each hit and when.
2. **Next shot** takes the 3D rally up to time t and predicts the next shot and its direction.
3. **Win probability** takes the same input and predicts who wins the rally.

The figures use the rally shown above. Its match was not in the training data for the predictions shown. The rackets are illustrations, not tracked.

## Evaluation

The data is broadcast professional singles matches from ShuttleSet [1] and ShuttleSet22 [2]. Every score compares a prediction with ShuttleSet's labels, in matches the model was not trained on.

```
94 matches

          72 in 5 folds         8       14
      ┌───┬───┬───┬───┬───┐ ┌───────┐ ┌─────┐
Run 1 │███│   │   │   │   │ │       │ │     │
Run 2 │   │███│   │   │   │ │ over- │ │final│
Run 3 │   │   │███│   │   │ │fitting│ │test │
Run 4 │   │   │   │███│   │ │ check │ │     │
Run 5 │   │   │   │   │███│ │       │ │     │
      └───┴───┴───┴───┴───┘ └───────┘ └─────┘
      ███ scored   blank: trained on
```

The 8 matches are kept out of the folds, to check that choosing models by their fold scores hasn't overfit to the folds. Some scores cover fewer than 72 matches, because 3 have no usable video and 2 more have damaged video.

## Rally reconstruction

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rally_reconstruction-dark.svg">
  <img src="docs/figures/rally_reconstruction-light.svg" alt="Broadcast video goes in. Each frame is read for the court, the players and the shuttle, with 3D bodies and rackets in testing. Boosted trees find the hits, each flight is fitted with gravity and drag, and a 3D rally comes out." width="100%">
</picture>

The court lines are used to calibrate the camera. YOLO11 [3] finds the players and WASB [4] tracks the shuttle. Boosted trees [5] detect each hit and which player made it. The shuttle's path between two hits is fitted with gravity and air drag to match the tracked shuttle. Each flight also has to start near the hitter, at the point where the previous one ended.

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
- A rally transformer, with tokens for the hitter, opponent and shuttle about every 0.1 s. It is pretrained to predict movement. The token design is from Birdseye [6].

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
- Poses are 2D, placed upright at each player's feet. 3D bodies [7] and rackets [8] are being tested.
- Win probability is close to chance until the last two strokes of a rally.
- Rally start and end times come from ShuttleSet, and the prediction time is set using the known hit time.
- The pipeline does not run live.

## Code

```
rallychain/
├── rallychain/       data loading, splits, call names, metrics
│   ├── eval/         scoring of every model
│   ├── nn/           next shot networks on ShuttleSet's labels
│   ├── sim/          rally simulator
│   └── tailor/       next shot adapted to one player
├── scripts/          training and scoring runs
├── analysis/         playstyle study
├── video/            first video prototype
├── review/           page for checking labels by hand
├── splits/           folds and held-out matches
├── results/          score of every run
└── docs/figures/     figures
    └── style/        scripts that draw them
```

Not on main yet: [rally reconstruction](https://github.com/melthu/rallychain/tree/claude/rally-reconstruction/reconstruction), [next shot from the 3D rally](https://github.com/melthu/rallychain/pull/29), [win probability from the 3D rally](https://github.com/melthu/rallychain/pull/33) and the [3D rally viewer](https://github.com/melthu/rallychain/pull/30).

```bash
pip install -r requirements.txt
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wywyWang/CoachAI-Projects ~/data/coachai-projects
python scripts/eval/run.py g1 lgbm_fe5_tuned --splits A --seeds 0   # one next-shot model
python scripts/eval/status.py                                       # current results
```

Match videos and the ShuttleSet data are not included.

## References

1. W.-Y. Wang, Y.-C. Huang, T.-U. Ik, W.-C. Peng. [ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for Badminton Tactical Analysis](https://arxiv.org/abs/2306.04948). arXiv:2306.04948, 2023.
2. W.-Y. Wang, W.-W. Du, W.-C. Peng, T.-U. Ik. [Benchmarking Stroke Forecasting with Stroke-Level Badminton Dataset](https://www.ijcai.org/proceedings/2024/1042). IJCAI, 2024.
3. G. Jocher, J. Qiu. [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/). Software, 2024.
4. S. Tarashima, M. A. Haq, Y. Wang, N. Tagawa. [Widely Applicable Strong Baseline for Sports Ball Detection and Tracking](https://arxiv.org/abs/2311.05237). BMVC, 2023.
5. G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, T.-Y. Liu. [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf). NeurIPS, 2017.
6. C. Zhang. [Birdseye: Full 3D Rally Reconstruction from Monocular Badminton Video](https://arxiv.org/abs/2612.20641). arXiv:2612.20641, 2026.
7. X. Yang et al. [SAM 3D Body: Robust Full-Body Human Mesh Recovery](https://arxiv.org/abs/2602.15989). arXiv:2602.15989, 2026.
8. L. Dong et al. [RacketVision: A Multiple Racket Sports Benchmark for Unified Ball and Racket Analysis](https://arxiv.org/abs/2511.17045). arXiv:2511.17045, 2025.
