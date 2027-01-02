"""Cut-video check: does a stroke row change when the video ends early? For a rally, the whole pipeline (frame features,
hit model, decoding, stroke features, 3D flight fit, type, landing) is re-run on the rally's frames with everything after a
cut point removed (shuttle and pose blanked, those frames never decoded), as if the broadcast stopped there. The rows before
the cut are compared with the same rally run uncut. Players' names come from the whole-match run (a match-level map).

check:  python reconstruction/cutcheck.py check '<CFG json>' --matches a,b --rallies 30 --offsets 0,-0.3 --out DIR
export: python reconstruction/cutcheck.py export '<CFG json>' [--matches ...] --offsets 0 --out DIR
  check: chosen rallies, cut at every predicted hit j >= 1 (plus offset seconds); writes rows.csv, summary.json/.txt.
  export: every rally of the matches, cut at every predicted hit j >= 1; writes live.csv: per cut the last row before it
  (the flight still in the air at the cut) as the cut run sees it, plus how many earlier rows changed.
Models: --load-models DIR (fold_<f>.pkl) or fit here (and --save-models DIR). Only fold models of split A/B, seed 0..."""
import os, sys, json, glob, pickle, argparse, time, multiprocessing as mp, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, f'{ROOT}/reconstruction', f'{ROOT}/video']
import strokes, framefeat, flight3d, camera
from rallychain.data import load_strokes

KEEP = ['set', 'rally', 'src_frame', 'frame', 'side', 'p', 'type', 'hitter', 'landing_cx', 'landing_cy', 'is_last', 'n_in_rally',
        'hit_feetx', 'hit_feety', 'rcv_feetx', 'rcv_feety'] + flight3d.COLS

def setup(over, ankle):
    strokes.CFG.update(over); framefeat.POSE_SCENE = strokes.CFG.get('pose_scene', False)
    framefeat.CLOCKFIX = strokes.CFG.get('clockfix', False); camera.FIT = strokes.CFG.get('camfit', False)
    if ankle: flight3d.ANKLE_PX = tuple(ankle)   # else keep the env default (RC_ANKLE_PX)
    assert not strokes.CFG.get('sameside'), 'sameside needs gold per fold; not supported here'

_W = {}
def _init(over, ankle, model_dir):
    setup(over, ankle); _W['dir'] = model_dir; _W['models'] = {}; _W['scene'] = {}

def _models(f):
    if f not in _W['models']:
        M = pickle.load(open(f"{_W['dir']}/fold_{f}.pkl", 'rb'))
        for c in (M[0], M[2], M[4]):
            if c is not None: c.set_params(n_jobs=1)
        _W['models'][f] = M
    return _W['models'][f]

def window(task):
    """task: (match, fold, a, z, cut, names, tag) -> stroke rows of the window (positions a..z-1), cut at src_frame cut."""
    m, f, a, z, cut, names, tag = task
    if m not in _W['scene']:
        sc = f'{framefeat.WORK}/{m}/scene.npy'; _W['scene'][m] = np.load(sc) if os.path.exists(sc) else None
    sc = _W['scene'][m]; sw = None if sc is None else np.r_[sc, np.ones(max(0, z - len(sc)))][a:z]
    F = framefeat.load(m, rows=(a, z), cut=cut); F['match'] = m
    strokes.F3CTX = (flight3d.context_cut(m, a, z, cut), {})
    S, _ = strokes.predict_match(m, F, _models(f), None, None, scene=sw, names=names)
    strokes.F3CTX = None
    if not len(S): return pd.DataFrame(columns=['match', 'tag', 'cut'] + KEEP)
    S = S[[c for c in KEEP if c in S.columns]].copy(); S.insert(0, 'cut', -1 if cut is None else cut); S.insert(0, 'tag', tag); S.insert(0, 'match', m)
    return S

def _warm(m):
    """Fit and store the 3D flights of one match's gold-timed strokes (what fit_fold's type model reads), in a worker."""
    gold = load_strokes(); F = strokes.frames(m, gold); g = gold[gold.match == m]; r, o = strokes.clk(m)
    idx = pd.Series(np.arange(len(F)), index=F.src_frame.values)
    gi = [(idx.get(int(round(x.frame_num * r)) + o), x) for x in g.itertuples()]
    S = pd.DataFrame([dict(i=i, seg=F.seg.iat[i], src_frame=int(F.src_frame.iat[i]), set=x.set, rally=x.rally,
                           side='far' if x.player_location_cy < 480 else 'near', type=x.shot) for i, x in gi if i is not None])
    strokes.stroke_feats(F, S); return m

THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
def _one_thread():   # spawned workers inherit the environment: one BLAS/OpenMP thread each, so procs x threads fits the cores
    old = {v: os.environ.get(v) for v in THREADS}; os.environ.update({v: '1' for v in THREADS}); return old
def _restore(old):
    for v, x in old.items():
        if x is None: os.environ.pop(v, None)
        else: os.environ[v] = x

def warm(ms, over, ankle, procs):
    t0 = time.time(); old = _one_thread()
    try:
        with mp.get_context('spawn').Pool(procs, initializer=_init, initargs=(over, ankle, None)) as pool:
            for n, m in enumerate(pool.imap_unordered(_warm, ms)): print('warm', n + 1, 'of', len(ms), m[:30], round(time.time() - t0), 's', flush=True)
    finally: _restore(old)

def _whole_rows(task):
    """Worker: one match's strokes, exactly as strokes.run's per-match loop makes them (models of its fold)."""
    m, f, tr = task; gold = load_strokes(); M = _models(f)
    S, _ = strokes.predict_match(m, strokes.frames(m, gold), M, tr, gold); return m, S

def run_parallel(split='A', seed=0, name='v0', matches=None, over=None, ankle=None, procs=None):
    """strokes.run with the 3D flight fits and the per-match predictions spread over procs worker processes; same CSVs."""
    over = over or {}; procs = procs or os.cpu_count(); ms = matches or strokes.ready()
    out_dir = f'{strokes.ROOT}/data/pred/{name}/{split}{seed}'; os.makedirs(out_dir, exist_ok=True); mdir = f'{out_dir}_models'
    warm(ms, over, ankle, procs)
    fold, gold = fit_models(ms, ms, split, seed, mdir)
    tasks = [(m, fold[m], [x for x in ms if fold[x] != fold[m]]) for m in ms if any(fold[x] != fold[m] for x in ms)]
    old = _one_thread(); t0 = time.time()
    try:
        with mp.get_context('spawn').Pool(procs, initializer=_init, initargs=(over, ankle, mdir)) as pool:
            for n, (m, S) in enumerate(pool.imap_unordered(_whole_rows, tasks)):
                if not len(S): pd.DataFrame().to_csv(f'{out_dir}/{m}.csv')
                else: S[['set', 'rally', 'frame', 'hitter', 'type', 'side', 'p', 'landing_cx', 'landing_cy']].to_csv(f'{out_dir}/{m}.csv', index=False)
                print('predict', n + 1, 'of', len(tasks), m[:30], round(time.time() - t0), 's', flush=True)
    finally: _restore(old)
    return out_dir

def fit_models(ms, targets, split, seed, model_dir):
    gold = load_strokes(); fold = dict(zip(strokes.FOLDS.match, strokes.FOLDS[f'fold_{split.lower()}'])); os.makedirs(model_dir, exist_ok=True)
    for f in sorted({fold[m] for m in targets}):
        p = f'{model_dir}/fold_{f}.pkl'
        if os.path.exists(p): continue
        t0 = time.time(); tr = [m for m in ms if fold[m] != f]
        pickle.dump(strokes.fit_fold(tr, gold, seed), open(p, 'wb')); print('fold', f, 'fit on', len(tr), 'matches', round(time.time() - t0), 's', flush=True)
    return fold, gold

def whole(m, f, gold):
    """Whole-match run (as strokes.run): rows, the seg -> name map, and each seg's framemap positions."""
    M = pickle.load(open(f"{_W['dir']}/fold_{f}.pkl", 'rb')); F = strokes.frames(m, gold)
    S, names = strokes.predict_match(m, F, M, None, gold)
    pos = {sg: (int(ix[0]), int(ix[-1]) + 1) for sg, ix in F.groupby('seg').indices.items()}
    return S, names, pos

def compare(base, cutrows, cut):
    """Rows of the uncut window before the cut vs the cut run's rows (matched within 3 source frames)."""
    B = base[base.src_frame < cut].sort_values('src_frame'); out = []
    C = cutrows.sort_values('src_frame'); used = set()
    for n, r in enumerate(B.itertuples()):
        d = np.abs(C.src_frame.values - r.src_frame); j = int(np.argmin(d)) if len(d) else -1
        ok = j >= 0 and d[j] <= 3 and j not in used
        if ok: used.add(j)
        c = C.iloc[j] if ok else None
        row = dict(role='last' if n == len(B) - 1 else 'earlier', found=ok, dframe=(c.src_frame - r.src_frame) if ok else np.nan,
                   same_type=ok and c.type == r.type, same_hitter=ok and c.hitter == r.hitter, same_side=ok and c.side == r.side,
                   dp=abs(c.p - r.p) if ok else np.nan,
                   dland_m=np.hypot(c.landing_cx - r.landing_cx, c.landing_cy - r.landing_cy) / camera.U if ok else np.nan,
                   dhit_m=np.hypot(c.hit_feetx - r.hit_feetx, c.hit_feety - r.hit_feety) / camera.U if ok else np.nan,
                   became_last=ok and c.is_last == 1 and r.is_last == 0)
        for k in flight3d.COLS: row['d' + k] = abs(c[k] - getattr(r, k)) if ok else np.nan
        out.append(row)
    extra = int(((C.src_frame < cut).values & ~np.isin(np.arange(len(C)), list(used))).sum())
    return out, extra

def summarize(R):
    s = {}
    for (off, role), g in R.groupby(['offset', 'role']):
        k = f'offset {off:+.1f}s, {role} rows'; f = g[g.found]
        s[k] = dict(rows=len(g), found=round(g.found.mean(), 4), same_type=round(f.same_type.mean(), 4), same_hitter=round(f.same_hitter.mean(), 4),
                    same_side=round(f.same_side.mean(), 4), became_last=round(f.became_last.mean(), 4), frame_moved=round((f.dframe != 0).mean(), 4),
                    **{f'{c}_{q}': round(float(np.nanquantile(f[c], qq)), 4) if f[c].notna().any() else None
                       for c in ['dland_m', 'dhit_m', 'dp', 'df3_apex', 'df3_land_dnet', 'df3_end_dnet', 'df3_speed', 'df3_z0'] for q, qq in (('med', .5), ('p90', .9))},
                    unchanged=round(float((f.same_type & f.same_hitter & (f.dframe == 0) & (f[[c for c in f.columns if c.startswith('df3_')]].fillna(0).max(1) < 1e-6)).mean()), 4))
    return s

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['check', 'export', 'warm']); ap.add_argument('over', default='{}')
    ap.add_argument('--split', default='A'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--matches', default='')
    ap.add_argument('--rallies', type=int, default=30); ap.add_argument('--min_hits', type=int, default=4); ap.add_argument('--offsets', default='0,-0.3')
    ap.add_argument('--out', required=True); ap.add_argument('--models', default=None); ap.add_argument('--ankle_px', default='')
    ap.add_argument('--procs', type=int, default=os.cpu_count()); ap.add_argument('--pick_seed', type=int, default=20261226); ap.add_argument('--part', default='0/1')
    a = ap.parse_args(); over = json.loads(a.over); ankle = [float(x) for x in a.ankle_px.split(',')] if a.ankle_px else None
    setup(over, ankle); os.makedirs(a.out, exist_ok=True); mdir = a.models or f'{a.out}/models'; _W['dir'] = mdir
    ms = strokes.ready(); targets = [m for m in a.matches.split(',') if m] or ms
    assert set(targets) <= set(ms), sorted(set(targets) - set(ms))
    if a.mode == 'warm':   # gold-stroke 3D flight caches only, for part i/n of the matches (shared by later runs)
        i, n = map(int, a.part.split('/')); warm(targets[i::n], over, ankle, a.procs); raise SystemExit(0)
    canary = set(pd.read_csv(f'{ROOT}/splits/canary_matches.csv').iloc[:, 0]) if os.path.exists(f'{ROOT}/splits/canary_matches.csv') else set()
    if a.mode == 'check': assert not set(targets) & canary, 'check runs on tuning matches only'
    if not a.models: warm(ms, over, ankle, a.procs)   # 3D flight caches of every match in parallel (fit_fold reads them)
    fold, gold = fit_models(ms, targets, a.split, a.seed, mdir)
    offs = [float(x) for x in a.offsets.split(',')]; tasks, meta, wholes = [], {}, {}
    for m in targets:
        S, names, pos = whole(m, fold[m], gold); wholes[m] = S
        fps = float(open(f'{framefeat.WORK}/{m}/fps.txt').read().split()[0])
        for sg, g in S.groupby('seg'):
            if sg == framefeat.CUT_SEG: continue
            meta[(m, sg)] = dict(fps=fps, src=g.sort_values('src_frame').src_frame.tolist(), set=int(g.set.iat[0]), rally=int(g.rally.iat[0]), pos=pos[sg], name=names.get(sg))
    keys = [k for k, v in meta.items() if len(v['src']) >= a.min_hits]
    if a.mode == 'check':
        rng = np.random.default_rng(a.pick_seed); keys = [keys[i] for i in sorted(rng.choice(len(keys), min(a.rallies, len(keys)), replace=False))]
    for (m, sg) in keys:
        v = meta[(m, sg)]; nm = {0: v['name']} if v['name'] is not None else {}
        tasks.append((m, fold[m], *v['pos'], None, nm, f'{sg}|base|0'))
        for j in range(1, len(v['src'])):
            for o in offs: tasks.append((m, fold[m], *v['pos'], int(v['src'][j] + round(o * v['fps'])), nm, f'{sg}|{j}|{o}'))
    print(a.mode, len(keys), 'rallies,', len(tasks), 'window runs on', a.procs, 'procs', flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(a.procs, initializer=_init, initargs=(over, ankle, mdir)) as pool:
        res = []
        for n, r in enumerate(pool.imap(window, tasks, chunksize=4)):
            res.append(r)
            if n % 200 == 0: print('window', n, 'of', len(tasks), round(time.time() - t0), 's', flush=True)
    W = pd.concat(res, ignore_index=True); W[['seg', 'j', 'offset']] = W.tag.str.split('|', expand=True); W['seg'] = W.seg.astype(int)
    # the uncut window must equal the whole-match run (same rows, same values): otherwise the cut comparison is not about the cut
    eq = []
    for (m, sg), v in meta.items():
        if (m, sg) not in keys: continue
        b = W[(W.match == m) & (W.seg == sg) & (W.j == 'base')].sort_values('src_frame'); w = wholes[m]; w = w[w.seg == sg].sort_values('src_frame')
        same = len(b) == len(w) and (b.src_frame.values == w.src_frame.values).all() and (b.type.values == w.type.values).all() and \
            np.allclose(b[flight3d.COLS].values.astype(float), w[flight3d.COLS].values.astype(float), equal_nan=True, atol=1e-6)
        eq.append(same)
    print('uncut window == whole-match run:', sum(eq), 'of', len(eq), 'rallies', flush=True)
    if a.mode == 'check':
        W.to_csv(f'{a.out}/rows.csv', index=False, float_format='%.5g'); R = []
        for (m, sg) in keys:
            b = W[(W.match == m) & (W.seg == sg) & (W.j == 'base')]
            for (j, o), c in W[(W.match == m) & (W.seg == sg) & (W.j != 'base')].groupby(['j', 'offset']):
                rows, extra = compare(b, c, int(c.cut.iat[0]))
                for r in rows: r.update(match=m, seg=sg, j=int(j), offset=float(o), extra=extra)
                R += rows
        R = pd.DataFrame(R); R.to_csv(f'{a.out}/compare.csv', index=False)
        summ = dict(rallies=len(keys), windows=len(tasks), uncut_equal=f'{sum(eq)}/{len(eq)}', cfg=over, ankle_px=ankle, by_group=summarize(R))
        json.dump(summ, open(f'{a.out}/summary.json', 'w'), indent=1, default=float); print(json.dumps(summ, indent=1, default=float))
    else:
        L = []
        for (m, sg, j, o), c in W[W.j != 'base'].groupby(['match', 'seg', 'j', 'offset']):
            b = W[(W.match == m) & (W.seg == sg) & (W.j == 'base')]; cut = int(c.cut.iat[0])
            rows, extra = compare(b, c, cut); live = c[c.src_frame < cut].sort_values('src_frame')
            if not len(live): continue
            r = live.iloc[-1].to_dict(); r.update(j=int(j), offset=float(o), earlier_changed=int(sum((not x['found']) or (not x['same_type']) or (not x['same_hitter']) or (x['df3_apex'] or 0) > 1e-6 for x in rows if x['role'] == 'earlier')), extra=extra)
            L.append(r)
        pd.DataFrame(L).to_csv(f'{a.out}/live.csv', index=False, float_format='%.5g'); print('live rows', len(L), flush=True)
    print('done', round(time.time() - t0), 's', flush=True)
