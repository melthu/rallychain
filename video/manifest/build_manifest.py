"""Map each tuning / canary match to a YouTube URL. Never emits a test match.
Sources: ShuttleSet/set/match.csv (url column) + dev_video_list.csv; ShuttleSet22 via unlinked_matches_youtube.csv
(joined on date + winner + loser). Writes video/manifest/manifest.csv."""
import os, sys, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from rallychain.data import norm_name, DATA_ROOT
folds = pd.read_csv(f'{ROOT}/splits/folds.csv'); canary = pd.read_csv(f'{ROOT}/splits/canary_matches.csv')
test = set(pd.read_csv(f'{ROOT}/splits/test_matches.csv').match)
m = pd.read_csv(f'{ROOT}/splits/matches.csv')
roles = pd.concat([folds.assign(role='tuning')[['match', 'role', 'fold_a', 'fold_b']], canary.assign(role='canary')[['match', 'role']]])
m = m.merge(roles, on='match')
assert not set(m.match) & test
ss = pd.read_csv(f'{DATA_ROOT}/ShuttleSet/set/match.csv'); ss['match'] = ss.video.map(norm_name)
dv = pd.read_csv(f'{HERE}/dev_video_list.csv'); dv['match'] = dv.video.map(norm_name)
url = dict(zip(ss.match, ss.url)); url.update({k: v for k, v in zip(dv.match, dv.url) if isinstance(v, str)})
fps = dict(zip(dv.match, dv.labels_fps))
ul = pd.read_csv(f'{HERE}/unlinked_matches_youtube.csv'); ul = ul[ul.split.astype(str).str.startswith('dev')]
key = lambda d, w, l: (str(d), norm_name(str(w)), norm_name(str(l)))  # noqa: E731
ulk = {key(r.date, r.winner, r.loser): r for r in ul.itertuples()}
rows = []
for r in m.itertuples():
    u, f, conf = url.get(r.match), fps.get(r.match), 'shuttleset'
    if u is None:
        k = ulk.get(key(r.date, r.winner, r.loser))
        if k is not None: u, f, conf = k.url, k.labels_fps, k.confidence
    rows.append(dict(match=r.match, video=r.video, role=r.role, fold_a=r.fold_a, fold_b=r.fold_b, source=r.source,
                     url=u, labels_fps=f, confidence=conf, strokes=r.strokes))
out = pd.DataFrame(rows); out.to_csv(f'{HERE}/manifest.csv', index=False)
print(out.groupby(['role', 'confidence'], dropna=False).size()); print('no url:', out[out.url.isna()].match.tolist())
