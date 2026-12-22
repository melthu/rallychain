"""Kaggle CPU kernel: perception eval (hillclimb.py runs + accept decision) off the Mac.
Inputs: rallychain-code (code tgz incl. results/ledger.jsonl), rallychain-evaldata (work.tar: data/work minus videos/thumbs,
coachai.tar: ShuttleSet), optional kernel outputs with out/work/<match>/ files that replace the base ones (e.g. re-tracked
rallies_ball.csv). CFG_INLINE (prepended by the pusher): {"overlay": [...kernel slugs or 'all'], "jobs": [{"model", "over",
"baseline", "decide", "splits", "seeds"}]}. Output: /kaggle/working/ledger_new.jsonl (lines to append to the repo ledger), pred/."""
import os, sys, glob, json, tarfile, subprocess, time, shutil
t0 = time.time()
CFG = dict(globals().get('CFG_INLINE', {}))
subprocess.run('pip install -q parse lightgbm 2>&1 | tail -1', shell=True)
W = '/kaggle/working'; ROOT = '/tmp/rallychain'
tarfile.open(glob.glob('/kaggle/input/**/rallychain_code.tgz', recursive=True)[0]).extractall('/tmp')
os.makedirs(f'{ROOT}/data/work', exist_ok=True)
tarfile.open(glob.glob('/kaggle/input/**/work.tar', recursive=True)[0]).extractall(f'{ROOT}/data')
tarfile.open(glob.glob('/kaggle/input/**/coachai.tar', recursive=True)[0]).extractall('/tmp')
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
    print('overlay', m, sorted(os.listdir(d)), flush=True)
for j in CFG.get('jobs', []):
    cmd = [sys.executable, 'perception/hillclimb.py', j['model'], json.dumps(j.get('over', {}))]
    if j.get('baseline'): cmd.append('--baseline')
    if j.get('decide'): cmd += ['--decide', j['decide']]
    env = dict(os.environ, HC_SPLITS=','.join(j.get('splits', ['A', 'B'])), HC_SEEDS=','.join(map(str, j.get('seeds', [0, 1, 2]))))
    subprocess.run(cmd, cwd=ROOT, env=env)
L = open(f'{ROOT}/results/ledger.jsonl').read().splitlines()[n0:]
open(f'{W}/ledger_new.jsonl', 'w').write('\n'.join(L) + '\n')
if os.path.isdir(f'{ROOT}/data/pred'): shutil.copytree(f'{ROOT}/data/pred', f'{W}/pred', dirs_exist_ok=True)
print('total min', round((time.time() - t0) / 60, 1), flush=True)
