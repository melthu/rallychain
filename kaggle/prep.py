"""Kaggle kernel: reconstruction pass + fine-tune prep for every rally clip in the attached rc-clips-* datasets.
GPU 0: TrackNetV3 (+InpaintNet, fast loader) with the checkpoint in TN_CKPT (default: original weights).
GPU 1: YOLO11s-pose (half precision).  Then CPU: shuttle pseudo-labels + TrackNet fine-tune export.
Outputs in /kaggle/working/out: work/<match>/ (everything but the video) and tn_ft/<match>.tar."""
import os, sys, glob, json, tarfile, subprocess, time, shutil
t0 = time.time()
CFG = dict(globals().get('CFG_INLINE', {}))
for p in glob.glob('/kaggle/input/**/prep_cfg.json', recursive=True): CFG = json.load(open(p))
subprocess.run('pip install -q ultralytics lap parse 2>&1 | tail -1', shell=True)
W = '/kaggle/working'; ROOT = '/tmp/rallychain'
tarfile.open(glob.glob('/kaggle/input/**/rallychain_code.tgz', recursive=True)[0]).extractall('/tmp')
WORK = f'{ROOT}/data/work'; os.makedirs(WORK, exist_ok=True)
for t in glob.glob('/kaggle/input/**/rc-clips-*/**/*.tar', recursive=True) + glob.glob('/kaggle/input/rc-clips-*/*.tar'):
    tarfile.open(t).extractall(WORK)
for d in glob.glob('/kaggle/input/**/rallies.mp4', recursive=True):   # Kaggle may unpack tars itself
    m = os.path.basename(os.path.dirname(d))
    if not os.path.exists(f'{WORK}/{m}/rallies.mp4'): shutil.copytree(os.path.dirname(d), f'{WORK}/{m}', dirs_exist_ok=True)
only = CFG.get('matches')
ms = sorted(m for m in os.listdir(WORK) if os.path.exists(f'{WORK}/{m}/rallies.mp4') and (not only or m in only))
print('matches', len(ms), ms, flush=True)
TN = f'{ROOT}/data/ext/TrackNetV3'; ck = CFG.get('tn_ckpt') or 'ckpts/TrackNet_best.pt'
if ck.startswith('/kaggle/input'): ck = glob.glob(ck, recursive=True)[0]
tn_list = [m for m in ms if CFG.get('redo_tracker') or not os.path.exists(f'{WORK}/{m}/rallies_ball.csv')]
pm = CFG.get('pose_matches')   # list, or true = all lacking pose.npz, or false
pose_list = [m for m in ms if not os.path.exists(f'{WORK}/{m}/pose.npz') and (pm is True or (isinstance(pm, list) and m in pm))]
def tn_code(lst): return f"""
import subprocess, sys, os, time
for m in {lst!r}:
    t = time.time(); c = '{WORK}/' + m + '/rallies.mp4'
    r = subprocess.run([sys.executable, 'predict.py', '--video_file', c, '--tracknet_file', '{ck}', '--inpaintnet_file', 'ckpts/InpaintNet_best.pt',
                        '--save_dir', '{WORK}/' + m, '--large_video', '--eval_mode', 'nonoverlap', '--batch_size', '16'], capture_output=True, text=True)
    print('TN', m, r.returncode, round(time.time() - t), r.stderr[-300:] if r.returncode else '', flush=True)
"""
def pose_code(lst): return f"""
import os, sys, time, numpy as np; sys.path[:0] = ['{ROOT}/reconstruction', '{ROOT}']
os.environ['RC_DEVICE'] = '0'; os.environ['RC_HALF'] = '1'; import features
for m in {lst!r}:
    t = time.time(); d = '{WORK}/' + m
    features.pose(d + '/rallies.mp4', np.load(d + '/H.npy'), d + '/pose.npz'); print('POSE', m, round(time.time() - t), flush=True)
"""
ngpu = int(subprocess.run('nvidia-smi -L | wc -l', shell=True, capture_output=True, text=True).stdout.strip() or 1)
def env(g, **k): return dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % ngpu), **k)
# 1) tracker, split over the GPUs
ps = [subprocess.Popen([sys.executable, '-c', tn_code(tn_list[g::ngpu])], cwd=TN, env=env(g, TN_FAST='2', TN_GPURESIZE='1')) for g in range(ngpu)]
for p in ps: p.wait()
print('tracker done min', round((time.time() - t0) / 60, 1), flush=True)
# 2) pose on the GPUs in the background while the CPU makes labels
pp = [subprocess.Popen([sys.executable, '-c', pose_code(pose_list[g::ngpu])], env=env(g)) for g in range(ngpu)] if pose_list else []
sys.path[:0] = [f'{ROOT}/reconstruction', ROOT]
OUT = f'{W}/out'; os.makedirs(f'{OUT}/tn_ft', exist_ok=True)
def label(m):
    import shuttle_labels, tn_export
    try:
        if CFG.get('labels', True) and os.path.exists(f'{WORK}/{m}/rallies_ball.csv'):
            L = shuttle_labels.build(m); L.to_csv(f'{WORK}/{m}/shuttle_labels.csv', index=False)
            st = shuttle_labels.selftest(m, L); tn_export.export(m)
            with tarfile.open(f'{OUT}/tn_ft/{m}.tar', 'w') as tf: tf.add(f'{tn_export.OUT}/{m}', arcname=m)
            return f'LABELS {m} {L.label.value_counts().to_dict()} {st}'
    except Exception as e: return f'PREP FAILED {m} {e!r}'
    return f'NO TRACK {m}'
from multiprocessing import Pool
with Pool(max(1, os.cpu_count() - 1)) as pool:
    for r in pool.imap_unordered(label, ms): print(r, flush=True)
for p in pp: p.wait()
for m in ms:
    dst = f'{OUT}/work/{m}'; os.makedirs(dst, exist_ok=True)
    for f in os.listdir(f'{WORK}/{m}'):
        if f not in ('rallies.mp4', 'thumbs.npy'): shutil.copy(f'{WORK}/{m}/{f}', dst)
print('total min', round((time.time() - t0) / 60, 1), flush=True)
