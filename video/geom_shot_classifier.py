"""How well can shot type be recovered from what a video pipeline can measure?
LightGBM on ShuttleSet dev matches (5-fold CV by match; the 14 locked test matches are dropped right after
loading) using only video-measurable geometry: hit point, landing/intercept point, flight time (frames),
both players' feet, serve flag, hit height (overhead or not, from pose). Then adds noise like a video
pipeline's errors to see how fast accuracy degrades. Also saves a model trained on all dev matches."""
import os, sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from rallychain.data import load_strokes, SHOT_TYPES, N_TYPES
from geom_features import featurize, FEATURES

folds = pd.read_csv(f'{ROOT}/splits/cv_folds.csv')
test = set(pd.read_csv(f'{ROOT}/splits/test_matches.csv').match)
d = load_strokes(); d = d[~d.match.isin(test)]
d = d[d.match.isin(folds.match)].merge(folds[['match', 'fold']], on='match')
for p in ['hit', 'landing', 'player_location', 'opponent_location']:
    d[p + '_x'], d[p + '_y'] = d[p + '_cx'], d[p + '_cy']
d = featurize(d, rally_col='rally_id')
d = d[d.y < N_TYPES].reset_index(drop=True)
PARAMS = dict(n_estimators=250, learning_rate=0.06, num_leaves=31, min_child_samples=30, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, n_jobs=4, verbose=-1)

def noisy(coord_sigma, frame_sigma, hh_flip, seed=0):
    rng = np.random.default_rng(seed); s = d.copy()
    for p in ['hit', 'landing', 'player_location', 'opponent_location']:
        for a in 'xy':
            s[p + '_' + a] = s[p + '_' + a] + (rng.normal(0, coord_sigma, len(s)) if coord_sigma else 0)
    if frame_sigma: s['frame_num'] = s.frame_num + np.round(rng.normal(0, frame_sigma, len(s)))
    if hh_flip: f = rng.random(len(s)) < hh_flip; s.loc[f, 'hit_height'] = 3 - s.loc[f, 'hit_height']
    return featurize(s, rally_col='rally_id')

def cv(X, feats):
    P = np.zeros((len(X), N_TYPES))
    for f in range(5):
        tr, va = (d.fold != f).values, (d.fold == f).values
        m = lgb.LGBMClassifier(**PARAMS).fit(X.loc[tr, feats], d.y[tr]); P[va] = m.predict_proba(X.loc[va, feats])
    y = d.y.values
    return dict(top1=(P.argmax(1) == y).mean(), top3=(np.argsort(-P, 1)[:, :3] == y[:, None]).any(1).mean(),
                nll=-np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean()), P

if __name__ == '__main__':
    out_csv = f'{HERE}/results/geom_shot_classifier.csv'; os.makedirs(f'{HERE}/results', exist_ok=True)
    noh = [f for f in FEATURES if f != 'hit_height']
    cfgs = [('geometry only', noh, 0, 0, 0), ('geometry + hit height', FEATURES, 0, 0, 0),
            ('+ coord noise 15u (30 cm)', FEATURES, 15, 0, 0), ('+ coord noise 30u (60 cm)', FEATURES, 30, 0, 0),
            ('+ 30 cm, frame noise 2, 10% hit-height flips', FEATURES, 15, 2, 0.1)]
    res = []
    for name, feats, cs, fs, hh in cfgs:
        X = noisy(cs, fs, hh); r, P = cv(X, feats); r['config'] = name; res.append(r)
        print(name, {k: round(v, 3) for k, v in r.items() if k != 'config'}, flush=True)
        pd.DataFrame(res).to_csv(out_csv, index=False)
        if name == 'geometry + hit height':
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(d.y, P.argmax(1), labels=range(N_TYPES), normalize='true')
            pd.DataFrame(cm, index=SHOT_TYPES, columns=SHOT_TYPES).to_csv(f'{HERE}/results/geom_confusion.csv')
            m = lgb.LGBMClassifier(**PARAMS).fit(d[FEATURES], d.y)
            pickle.dump(dict(model=m, features=FEATURES, classes=SHOT_TYPES), open(f'{HERE}/results/geom_model.pkl', 'wb'))
    print('n strokes', len(d), flush=True)
