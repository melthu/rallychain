# Style of the README figures

The rules that `rally_reconstruction.py`, `next_shot.py`, `win_probability.py` and `evaluation.py` follow. To draw a new figure in the same style:

1. Read the rules below and look at the figures in `docs/figures/`.
2. Copy the closest script: `next_shot.py` for a model, `win_probability.py` for a model built on another one, `rally_reconstruction.py` for a pipeline of steps.
3. Draw with `kit.py` (panels, boxes, arrows, tokens, transformer blocks, colors) and `court.py` (the court, players, rackets and flights from `rally.json`). If something is missing, add it to the kit so that every figure can use it.
4. Run `python docs/figures/style/next_shot.py docs/figures`. It writes a light and a dark SVG. Needs only numpy.
5. Look at both at full width and at about 840 px, the width on GitHub. Check them against every rule here and against the other figures.

Layers, counts and percentages come from the code and from real runs, never from memory. Broadcast frames are never used: video is redrawn from the tracks.

## Words
- One name per thing, in every figure: Hitter, Opponent, Shuttle, Racket, Shot (18 types), Direction (given the shot), 2D pose (until the models get 3D joints), position, velocity (court position only), positional encoding (order in the sequence).
- A token row is one player for the whole rally. Hitter = the player whose shot is predicted. Where the network runs once from each side (win probability), the two runs are drawn side by side, "From Chou's side" and "From Momota's side", with that player's token on top.
- Read every label as someone who has never seen the model: what does it mean, whose number is it, at what moment? If that takes a guess, change the label or the picture. A note under a model says what it predicts.
- Gray notes under a name: one line, lowercase, things separated by commas. Never "+" or a dash. Two words that belong together can take "and" ("who and when").
- Extra detail in a subtitle goes in parentheses: "one row per shot (237 numbers)".
- Short, no formulas. Names of standard parts only.

## Text sizes
- 23 bold: panel titles. 18: names (bold), subtitles and text in boxes. 16 gray: notes under a name or a picture. Nothing else.
- Subtitle always under the panel title, never beside it.

## Color
- Blue and red = the two players, same order everywhere (blue, red). Yellow = the shuttle only. Racket see-through gray (dashed when drawn large) in every 3D picture until a model uses it, then solid gray. Solid in video frames, where it is really visible.
- Boxes: orange = attention or network, blue = feed-forward, pale yellow = other learned part (MLP, layer norm, output heads), white = not learned.
- Dashed gray = planned. Dashed purple with a tag = testing. Pale yellow with "?" = what is predicted.

## Models
- Every transformer gets the same open block, read bottom to top, with its number of layers at the top right.
- A cell in a player's color says what that player does ("Momota wins" in red, never "Chou loses").
- A vector that comes out of a network is a small gray heatmap of its real values, one cell per number (`numbers()` in the kit). Never in a player's color: it mixes both players and the shuttle.
- How far apart the tokens are goes after the time arrow ("every 0.1 s"), not in the subtitle.
- A box holds the step, never its result: the numbers that come out are drawn after an arrow.
- Input name, its own MLP, its token, then the tokens over time, then the block, then named heads.
- Tokens are plain cells. Things in the same moment are stacked, things in order run left to right. Two colors touching = one token holding both.
- Every next shot model ends in Shot and Direction. A figure for a model built on another one starts where the other figure stops: the borrowed network is one box with its tokens, "from next shot, not retrained", and every part it reuses is drawn and named the same in both.

## Layout
- Input (green outline) on the left, models in the middle, output (white card) on the right.
- Straight arrows. Bent ones only where a path splits or joins.
- One 3D court picture, from the raised side corner, whole court visible, several shots, hits numbered in the hitter's color.
- Hits are numbered in the hitter's color. Predicted shots are yellow like every flight, lettered A to D in white, thicker = likelier, and joined to the list by the letter.
- Input and output boxes are the same height. Arrows split from the middle of the input box. Video = one strip of film, never separate frames. A 3D rally box always has the court, the hits timeline, then the color list (dashed gray = planned, dashed purple = testing).
- Several small models side by side: each gets a picture of what it does, its name above and its answer next to it, and their lines join where the answers are combined. No stack of boxes that only hold words.
- Output boxes end in the same rows: mark, name, a short gray note on what really happened, percent, gray bar. Two chances that add up to 100% share one bar in the two players' colors instead.
- Charts: solid thin grid lines, the line in the player's color, the same numbered hits under it.
- A figure about the data uses one plain cell per match or stroke, the same color for the same role in every panel, and a count next to it.
- Real rally and real numbers. Sketched lines are dashed.
