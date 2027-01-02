<div align="center">

# RallyChain

**Predicting the next shot in badminton from match video**

Melvin Thu

</div>

RallyChain rebuilds a badminton rally in 3D from one broadcast camera, then gives the chance of every shot that could come next and where it will go. It covers elite singles, and is trained and scored on the stroke labels of [ShuttleSet and ShuttleSet22](https://github.com/wywyWang/CoachAI-Projects).

## Perception: video to 3D rally

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/perception-dark.svg">
  <img src="docs/figures/perception-light.svg" alt="Broadcast video goes in. Each frame is read for the court, the players and the shuttle, with 3D bodies and rackets in testing. Boosted trees find the hits, each flight is fitted with gravity and drag, and a 3D rally comes out." width="100%">
</picture>

One camera cannot see depth, so physics fills it in. The court lines give the camera's position, and the hits cut the rally into flights. Each flight is the path under gravity and drag that best matches the tracked shuttle, starting near the hitter and where the last flight ended. Players are flat cutouts at their feet for now. 3D bodies and rackets are in testing.

## Next shot: 3D rally to next call

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/next_shot-dark.svg">
  <img src="docs/figures/next_shot-light.svg" alt="The 3D rally so far goes into boosted trees, a flight transformer and a rally transformer. Their chances are mixed, adjusted by what each player did earlier in the match, and a chance for each call comes out." width="100%">
</picture>

A call is a shot plus a direction, such as "cross smash". There are 15 shots and 3 directions.

- **Boosted trees** read one row per shot: positions, past flights, movement and player names.
- **Flight transformer** reads the rally as a list of flights, predicts the next one, and names the shot.
- **Rally transformer** reads hitter, opponent and shuttle about every 0.1 s. It first learns how they move, then the call. Its tokens follow [Birdseye](https://github.com/CiroZhang/Birdseye-v2).
- **Player history** adjusts the mix after each rally, using what each player has hit so far in the match.

*Both drawings show a real rally: Momota v Axelsen, Malaysia Masters 2020 final. The forecast comes from models that never saw this match. Rackets are sketched in.*

## Results

Everything is scored against ShuttleSet's labels, on matches the models did not train on (five folds). 14 more matches are locked for one final test.

| Next call (52,927 strokes, 67 matches) | Log loss ↓ | Top call right | In top three |
|---|---:|---:|---:|
| Baseline: how often each call follows the last shot | 2.189 | 27.1% | 58.5% |
| **RallyChain, at the hit** | **1.836** | **37.4%** | **70.4%** |
| RallyChain, 0.3 s before the hit | 1.959 | 33.1% | 65.9% |

Our best model on ShuttleSet's hand labels gets 1.919 at the hit on the same strokes. Video does better because it also shows how the players move.

| Perception (69 matches) | |
|---|---:|
| Hits found within 3 frames (F1) | 0.94 |
| Right player | 99% |
| Right shot type, out of 18 | 78% |
| Landing spot, median error | 0.51 m |

**Not solved yet:** rally start and end times come from ShuttleSet, the forecast moment is set from the known hit time, and the video is processed whole instead of live.

## Other models

These read ShuttleSet's hand labels.

| Question | Answer so far |
|---|---|
| Who will win the rally? | Close to a coin flip until the last two strokes (AUC 0.555 overall) |
| What is the best shot? | The model's pick adds an estimated 2.3 points of win chance, not yet confirmed |
| Can we simulate rallies? | Length and shot mix match real ones, but a classifier can still tell them apart (AUC 0.65) |
| Do players have a stable style? | Partly: matched to their other matches in the top five 57% of the time, against 18% by chance |

## Code

| Where | What |
|---|---|
| `rallychain/`, `scripts/` | Data loading, scoring, and the models on hand labels |
| `splits/`, `results/` | Which match is in which set, and every scored run |
| Branch [`claude/perception-hillclimb`](https://github.com/melthu/rallychain/tree/claude/perception-hillclimb) | Perception |
| [PR 29](https://github.com/melthu/rallychain/pull/29) | Next shot from the 3D rally |
| [PR 30](https://github.com/melthu/rallychain/pull/30) | Interactive 3D rally viewer |

```bash
pip install -r requirements.txt
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wywyWang/CoachAI-Projects ~/data/coachai-projects
python scripts/eval/run.py g1 lgbm_fe5_tuned --splits A --seeds 0   # train and score next shot on hand labels
python scripts/eval/status.py                                       # current results
```

Match videos and the ShuttleSet data are not included.

## Built on

[ShuttleSet](https://arxiv.org/abs/2306.04948), [ShuttleSet22](https://arxiv.org/abs/2306.15664), [Birdseye](https://arxiv.org/abs/2612.20641), [WASB](https://arxiv.org/abs/2311.05237) (shuttle tracking), [YOLO11](https://docs.ultralytics.com/models/yolo11/) (players) and LightGBM.
