"""Kaggle CPU kernel: main-camera score per frame of every rally clip (shuttle_labels.scene on 64x36 thumbnails, read in
order). Inputs: rallychain-code, rc-clips-* datasets (tars or Kaggle-extracted dirs). Output: out/work/<m>/scene.npy."""
import os, sys, glob, tarfile, shutil, time
from multiprocessing import Pool
t0 = time.time(); ROOT = '/tmp/rallychain'; W = '/kaggle/working'
tarfile.open(glob.glob('/kaggle/input/**/rallychain_code.tgz', recursive=True)[0]).extractall('/tmp')
sys.path.insert(0, f'{ROOT}/reconstruction'); import numpy as np, shuttle_labels as SL
vids = {}
for d in glob.glob('/kaggle/input/**/rallies.mp4', recursive=True): vids[os.path.basename(os.path.dirname(d))] = d
for t in [p for p in glob.glob('/kaggle/input/**/*.tar', recursive=True) if os.path.isfile(p) and 'rc-clips' in p]:
    m = os.path.basename(t)[:-4]
    if m in vids: continue
    tarfile.open(t).extractall(f'/tmp/clips/{m}'); v = glob.glob(f'/tmp/clips/{m}/**/rallies.mp4', recursive=True)
    if v: vids[m] = v[0]
print('clips', len(vids), flush=True)
def one(m):
    try:
        c = SL.scene(SL.thumbs(vids[m])); os.makedirs(f'{W}/out/work/{m}', exist_ok=True); np.save(f'{W}/out/work/{m}/scene.npy', c.astype(np.float32))
        return m, len(c), float((c < SL.OFF_CORR).mean())
    except Exception as e: return m, -1, str(e)
with Pool(os.cpu_count()) as p:
    for r in p.imap_unordered(one, sorted(vids)): print('SCENE', *r, flush=True)
print('total min', round((time.time() - t0) / 60, 1), flush=True)
