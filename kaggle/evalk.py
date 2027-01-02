"""Kaggle CPU kernel: reconstruction eval (hillclimb.py runs + accept decision) off the Mac.
Inputs: rallychain-code (code tgz incl. results/ledger.jsonl), rallychain-evaldata (work.tar: data/work minus videos/thumbs,
coachai.tar: ShuttleSet), optional kernel outputs with out/work/<match>/ files that replace the base ones (e.g. re-tracked
rallies_ball.csv). CFG_INLINE (prepended by the pusher): {"overlay": [...kernel slugs or 'all'], "jobs": [{"model", "over",
"baseline", "decide", "splits", "seeds"}]}. Output: /kaggle/working/ledger_new.jsonl (lines to append to the repo ledger), pred/."""
import os, sys, glob, json, tarfile, subprocess, time, shutil
t0 = time.time()
CFG = dict(globals().get('CFG_INLINE', {}))
KNOWN, JOB_KNOWN = {'overlay', 'jobs', 'clean', 'clean_only', 'ball_csv', 'save_f3d', 'export', 'ball_fuse', 'rally3d', 'camfit', 'f3fix', 'f3only'}, {'model', 'over', 'baseline', 'decide', 'splits', 'seeds'}
bad = set(CFG) - KNOWN | {k for j in CFG.get('jobs', []) for k in set(j) - JOB_KNOWN}
if bad: raise SystemExit(f'unknown setting(s) {sorted(bad)}; top level {sorted(KNOWN)}, per job {sorted(JOB_KNOWN)}')
STEPS = {'overlay': [], 'clean': [], 'ball_csv': []}   # what really ran, written into every ledger line of this kernel
subprocess.run('pip install -q parse lightgbm 2>&1 | tail -1', shell=True)
W = '/kaggle/working'; ROOT = '/tmp/rallychain'
tarfile.open(glob.glob('/kaggle/input/**/rallychain_code.tgz', recursive=True)[0]).extractall('/tmp')
os.makedirs(f'{ROOT}/data/work', exist_ok=True)
def unpack(name, dst):   # Kaggle may have unpacked the dataset's tar already
    t = [p for p in glob.glob(f'/kaggle/input/**/{name}', recursive=True) if os.path.isfile(p)]
    if t: tarfile.open(t[0]).extractall(dst); return True
unpack('coachai.tar', '/tmp')
if not os.path.exists('/tmp/coachai-projects'):
    d = sorted(glob.glob('/kaggle/input/**/coachai-projects/', recursive=True), key=len)[0]; shutil.copytree(d, '/tmp/coachai-projects')
unpack('work.tar', f'{ROOT}/data')
if len(os.listdir(f'{ROOT}/data/work')) < 5:
    for fm in [p for p in glob.glob('/kaggle/input/**/framemap.csv', recursive=True) if '/out/work/' not in p]:
        d = os.path.dirname(fm); shutil.copytree(d, f'{ROOT}/data/work/{os.path.basename(d)}', dirs_exist_ok=True)
print('work', len(os.listdir(f'{ROOT}/data/work')), flush=True)
os.environ['RALLYCHAIN_DATA'] = '/tmp/coachai-projects'
n0 = sum(1 for _ in open(f'{ROOT}/results/ledger.jsonl'))
# overlay re-run outputs (only the listed files; the 3D-flight cache is derived from the track, so it is dropped)
KEEP = ('rallies_ball.csv', 'pose.npz')
OV = CFG.get('overlay', [])   # input-name substrings in order; later ones win
def rank(d): return max([i for i, k in enumerate(OV) if k in d] or [-1])
dirs = sorted(glob.glob('/kaggle/input/**/out/work/*/', recursive=True), key=rank)
for d in dirs:
    if OV and rank(d) < 0: continue
    m = os.path.basename(d.rstrip('/')); dst = f'{ROOT}/data/work/{m}'
    if not os.path.isdir(dst) and not os.path.exists(f'{d}/framemap.csv'): continue
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(d):
        if f in KEEP or not os.path.exists(f'{dst}/{f}'): shutil.copy(f'{d}/{f}', dst)
    if os.path.exists(f'{dst}/flight3d_cache.pkl') and os.path.exists(f'{d}/rallies_ball.csv'): os.remove(f'{dst}/flight3d_cache.pkl')
    if os.path.exists(f'{dst}/pose.npz') and os.path.exists(f'{dst}/rallies_ball.csv'): open(f'{dst}/features.done', 'w').write('ok')
    STEPS['overlay'].append(m); print('overlay', m, sorted(os.listdir(d)), flush=True)
if CFG.get('ball_csv'):   # replace every match's shuttle track with <match>_<suffix>.csv from an attached kernel output (e.g. WASB)
    suf = CFG['ball_csv']
    for p in glob.glob(f'/kaggle/input/**/*_{suf}.csv', recursive=True):
        m = os.path.basename(p)[:-len(suf) - 5]; dst = f'{ROOT}/data/work/{m}'
        if not os.path.isdir(dst): continue
        if sum(1 for _ in open(p)) < 100: STEPS.setdefault('ball_csv_empty', []).append(m); continue   # tracker read no video frames: keep the stock track
        if CFG.get('ball_fuse'):   # fill WASB gaps with stock points that join smoothly, main camera only (reconstruction/fuse_track.py)
            sys.path.insert(0, f'{ROOT}/reconstruction'); import numpy as np, pandas as pd, fuse_track, shuttle_labels as SL
            sc = f'{dst}/scene.npy'; main = np.load(sc) >= SL.OFF_CORR if os.path.exists(sc) else None
            fu, nf = fuse_track.fuse(pd.read_csv(p), pd.read_csv(f'{dst}/rallies_ball.csv'), main); fu.to_csv(f'{dst}/rallies_ball.csv', index=False)
            print('fuse', m, nf, 'main' if main is not None else 'no scene', flush=True)
        else: shutil.copy(p, f'{dst}/rallies_ball.csv')
        if os.path.exists(f'{dst}/flight3d_cache.pkl'): os.remove(f'{dst}/flight3d_cache.pkl')
        STEPS['ball_csv'].append(m)
    print('ball_csv', suf, len(STEPS['ball_csv']), 'empty, stock kept:', STEPS.get('ball_csv_empty'), flush=True)
    if len(STEPS['ball_csv']) < 67: raise SystemExit(f"ball_csv {suf}: only {len(STEPS['ball_csv'])} matches")
if CFG.get('clean'):   # automatic track cleanup (reconstruction/clean_track.py) wherever a scene.npy (main-camera score) exists
    sys.path.insert(0, f'{ROOT}/reconstruction'); import numpy as np, pandas as pd, clean_track
    if CFG.get('clean_only'): assert set(CFG['clean_only']) <= set(clean_track.STEPS), CFG['clean_only']; clean_track.ONLY = set(CFG['clean_only'])
    for sc in glob.glob(f'{ROOT}/data/work/*/scene.npy'):
        d = os.path.dirname(sc); fm = pd.read_csv(f'{d}/framemap.csv'); rb = pd.read_csv(f'{d}/rallies_ball.csv')
        out, st = clean_track.clean(rb, np.load(sc), (fm.set.values * 1000 + fm.rally.values)[:len(rb)])
        out.to_csv(f'{d}/rallies_ball.csv', index=False)
        if os.path.exists(f'{d}/flight3d_cache.pkl'): os.remove(f'{d}/flight3d_cache.pkl')
        STEPS['clean'].append(os.path.basename(d)); print('clean', os.path.basename(d), st, flush=True)
for j in CFG.get('jobs', []):
    cmd = [sys.executable, 'reconstruction/hillclimb.py', j['model'], json.dumps(j.get('over', {}))]
    if j.get('baseline'): cmd.append('--baseline')
    if j.get('decide'): cmd += ['--decide', j['decide']]
    env = dict(os.environ, HC_SPLITS=','.join(j.get('splits', ['A', 'B'])), HC_SEEDS=','.join(map(str, j.get('seeds', [0, 1, 2]))))
    if subprocess.run(cmd, cwd=ROOT, env=env).returncode: raise SystemExit(f'job failed: {j}')
if CFG.get('save_f3d'):   # keep the per-match 3D flight fits (the 3D rally) next to the stroke predictions
    os.makedirs(f'{W}/f3d', exist_ok=True); nf = 0
    for d in glob.glob(f'{ROOT}/data/work/*/'):
        p = [q for q in (f'{d}/flight3d_cache_camfit_fix_last.pkl', f'{d}/flight3d_cache_fix_last.pkl', f'{d}/flight3d_cache_camfit_fix.pkl', f'{d}/flight3d_cache_fix.pkl', f'{d}/flight3d_cache_camfit.pkl', f'{d}/flight3d_cache.pkl') if os.path.exists(q)]
        if p: shutil.copy(p[0], f'{W}/f3d/{os.path.basename(d.rstrip("/"))}.pkl'); nf += 1
    for p in glob.glob(f'{ROOT}/data/work/*/fine.txt'): shutil.copy(p, f'{W}/f3d/{os.path.basename(os.path.dirname(p))}_clock.txt')   # the label-time offset each match used
    print('saved 3D fits', nf, flush=True)
if os.path.isdir(f'{ROOT}/data/pred'): shutil.copytree(f'{ROOT}/data/pred', f'{W}/pred', dirs_exist_ok=True)   # before export, so a failed export keeps the preds
if CFG.get('export'):   # x̂ export of a finished run: {model, split, seed, clockfix}; preds and 3D fits from this run or an attached run's output
    X = CFG['export']; pd_ = f"{ROOT}/data/pred/{X['model']}/{X['split']}{X.get('seed', 0)}"
    if not glob.glob(f'{pd_}/*.csv'):
        src = [d for d in glob.glob(f"/kaggle/input/**/pred/{X['model']}/{X['split']}{X.get('seed', 0)}/", recursive=True)]
        shutil.copytree(src[0], pd_, dirs_exist_ok=True)
        for p in glob.glob('/kaggle/input/**/f3d/*.pkl', recursive=True):
            m = os.path.basename(p)[:-4]
            if os.path.isdir(f'{ROOT}/data/work/{m}'): shutil.copy(p, f'{ROOT}/data/work/{m}/flight3d_cache' + ('_camfit' if CFG.get('camfit') else '') + ('_fix' if CFG.get('f3fix') else '') + ('_last' if CFG.get('f3fix') and os.environ.get('RC_F3LAST', '1') == '1' else '') + '.pkl')
        for p in glob.glob('/kaggle/input/**/f3d/*_clock.txt', recursive=True):   # the run's clock (fine.txt is made during a run, not stored in work.tar for every match)
            m = os.path.basename(p)[:-10]
            if os.path.isdir(f'{ROOT}/data/work/{m}'): shutil.copy(p, f'{ROOT}/data/work/{m}/fine.txt')
    sys.path.insert(0, f'{ROOT}/reconstruction'); import export_xhat, camera; camera.FIT = bool(CFG.get('camfit'))
    os.makedirs(f'{W}/export', exist_ok=True)
    print('export', export_xhat.export(X['model'], X['split'], X.get('seed', 0), out=f"{W}/export/xhat_{X['model'].replace('@', '_')}_{X['split']}{X.get('seed', 0)}.csv",
                                       f3d=True, clockfix=X.get('clockfix', False)), flush=True)
    for p in glob.glob(f'{ROOT}/data/work/*/fine.txt'): shutil.copy(p, f'{W}/export/clock_{os.path.basename(os.path.dirname(p))}.txt')
    shutil.copy(f'{ROOT}/splits/clockfix.csv', f'{W}/export/clockfix.csv')
if CFG.get('clean') and not STEPS['clean']: raise SystemExit('clean was asked for but ran on no match')
ALL = [json.loads(x) for x in open(f'{ROOT}/results/ledger.jsonl').read().splitlines()]
L, same = [], []
for r in ALL[n0:]:
    r['steps'] = {'overlay_matches': len(STEPS['overlay']), 'clean_matches': len(STEPS['clean']), 'clean_only': CFG.get('clean_only'), 'ball_csv': [CFG.get('ball_csv'), len(STEPS['ball_csv'])], 'ball_csv_empty': STEPS.get('ball_csv_empty')}
    for b in ALL[:n0]:   # a run that scores exactly like an earlier different model probably changed nothing
        if b.get('kind') == 'run' and b.get('model') != r.get('model') and b.get('split') == r.get('split') and b.get('seed') == r.get('seed') \
                and b.get('matches') == r.get('matches') and b.get('overall') == r.get('overall'):
            r['identical_to'] = b['model']; same.append((r['model'], b['model']))
    L.append(json.dumps(r))
open(f'{W}/ledger_new.jsonl', 'w').write('\n'.join(L) + '\n')
if os.path.isdir(f'{ROOT}/data/pred'): shutil.copytree(f'{ROOT}/data/pred', f'{W}/pred', dirs_exist_ok=True)
print('total min', round((time.time() - t0) / 60, 1), flush=True)
if same: raise SystemExit(f'IDENTICAL to an earlier model (nothing changed?): {same}')

if CFG.get('rally3d'):   # 3D rally for every match from an attached run's predictions: {model, split, seed, camfit}
    X = CFG['rally3d']; src = glob.glob(f"/kaggle/input/**/pred/{X['model']}/{X['split']}{X.get('seed', 0)}/", recursive=True)[0]
    for p in glob.glob('/kaggle/input/**/f3d/*_clock.txt', recursive=True):
        m = os.path.basename(p)[:-10]
        if os.path.isdir(f'{ROOT}/data/work/{m}'): shutil.copy(p, f'{ROOT}/data/work/{m}/fine.txt')
    sys.path.insert(0, f'{ROOT}/reconstruction'); import camera, framefeat, rally3d_all
    camera.FIT = bool(X.get('camfit')); framefeat.CLOCKFIX = True
    rally3d_all.main(src, f'{W}/r3d', only=tuple(X.get('only', ())), procs=os.cpu_count()); print('rally3d done', flush=True)

def _f3one(a):
    m, src = a; import numpy as np, pandas as pd, framefeat, flight3d, camera
    try:
        p = pd.read_csv(f'{src}/{m}.csv'); F = framefeat.load(m); r, o = framefeat.clock(m); idx = pd.Series(np.arange(len(F)), index=F.src_frame.values)
        k = [idx.get(int(round(fr * r + o))) for fr in p.frame]; ok = [x is not None for x in k]
        S = pd.DataFrame(dict(i=[x for x in k if x is not None], side=p.side.values[ok])); S['seg'] = F.seg.values[S.i.values]
        S = S.sort_values(['seg', 'i']).reset_index(drop=True); t = time.time(); flight3d.feats(m, F, S)
        os.makedirs(f'{W}/f3d', exist_ok=True); shutil.copy(flight3d.cache_path(m, f'{ROOT}/data/work'), f'{W}/f3d/{m}_flight3d_cache_camfit_fix_last.pkl')
        print(m, len(S), 'strokes', round(time.time() - t), 's', flush=True); return m
    except Exception as e: print('FAILED', m, repr(e), flush=True); return None
if CFG.get('f3only'):   # stroke-file 3D fits only (flight3d with contact + last-shot fix) from an attached run's predictions, saved per match
    X = CFG['f3only']; src = glob.glob(f"/kaggle/input/**/pred/{X['model']}/{X['split']}{X.get('seed', 0)}/", recursive=True)[0]
    for p in glob.glob('/kaggle/input/**/f3d/*_clock.txt', recursive=True):
        m = os.path.basename(p)[:-10]
        if os.path.isdir(f'{ROOT}/data/work/{m}'): shutil.copy(p, f'{ROOT}/data/work/{m}/fine.txt')
    sys.path.insert(0, f'{ROOT}/reconstruction'); import camera, framefeat, flight3d
    camera.FIT = True; framefeat.CLOCKFIX = True; assert flight3d.FIX and flight3d.LAST
    ms = [m for m in X['only'] if os.path.exists(f'{src}/{m}.csv')]; print('f3only', len(ms), 'matches', flush=True)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(os.cpu_count()) as pool: done = pool.map(_f3one, [(m, src) for m in ms], chunksize=1)
    print('f3only done', sum(d is not None for d in done), 'of', len(ms), flush=True)
