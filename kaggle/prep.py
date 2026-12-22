"""Kaggle kernel: perception pass + fine-tune prep for every rally clip in the attached rc-clips-* datasets.
GPU 0: TrackNetV3 (+InpaintNet, fast loader) with the checkpoint in TN_CKPT (default: original weights).
GPU 1: YOLO11s-pose (half precision).  Then CPU: shuttle pseudo-labels + TrackNet fine-tune export.
Outputs in /kaggle/working/out: work/<match>/ (everything but the video) and tn_ft/<match>.tar."""
import os, sys, glob, json, tarfile, subprocess, time, shutil
t0 = time.time()
CFG = {}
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
pose_list = [m for m in ms if CFG.get('pose', True) and not os.path.exists(f'{WORK}/{m}/pose.npz')]
tn_code = f"""
import subprocess, sys, os, time
for m in {tn_list!r}:
    t = time.time(); c = '{WORK}/' + m + '/rallies.mp4'
    r = subprocess.run([sys.executable, 'predict.py', '--video_file', c, '--tracknet_file', '{ck}', '--inpaintnet_file', 'ckpts/InpaintNet_best.pt',
                        '--save_dir', '{WORK}/' + m, '--large_video', '--eval_mode', 'nonoverlap', '--batch_size', '16'], capture_output=True, text=True)
    print('TN', m, r.returncode, round(time.time() - t), r.stderr[-300:] if r.returncode else '', flush=True)
"""
pose_code = f"""
import os, sys, time, numpy as np; sys.path[:0] = ['{ROOT}/perception', '{ROOT}']
os.environ['RC_DEVICE'] = '0'; os.environ['RC_HALF'] = '1'; import features
for m in {pose_list!r}:
    t = time.time(); d = '{WORK}/' + m
    features.pose(d + '/rallies.mp4', np.load(d + '/H.npy'), d + '/pose.npz'); print('POSE', m, round(time.time() - t), flush=True)
"""
env0 = dict(os.environ, CUDA_VISIBLE_DEVICES='0', TN_FAST=str(os.cpu_count()), TN_GPURESIZE='1')
ngpu = int(subprocess.run('nvidia-smi -L | wc -l', shell=True, capture_output=True, text=True).stdout.strip() or 1)
env1 = dict(os.environ, CUDA_VISIBLE_DEVICES='1' if ngpu > 1 else '0')
pt = subprocess.Popen([sys.executable, '-c', tn_code], cwd=TN, env=env0)
pp = subprocess.Popen([sys.executable, '-c', pose_code], env=env1)
pt.wait(); pp.wait()
sys.path[:0] = [f'{ROOT}/perception', ROOT]
import shuttle_labels, tn_export
OUT = f'{W}/out'; os.makedirs(f'{OUT}/tn_ft', exist_ok=True)
for m in ms:
    try:
        if CFG.get('labels', True) and os.path.exists(f'{WORK}/{m}/rallies_ball.csv'):
            L = shuttle_labels.build(m); L.to_csv(f'{WORK}/{m}/shuttle_labels.csv', index=False)
            print('LABELS', m, L.label.value_counts().to_dict(), shuttle_labels.selftest(m, L), flush=True)
            tn_export.export(m)
            with tarfile.open(f'{OUT}/tn_ft/{m}.tar', 'w') as tf: tf.add(f'{tn_export.OUT}/{m}', arcname=m)
    except Exception as e: print('PREP FAILED', m, repr(e), flush=True)
    dst = f'{OUT}/work/{m}'; os.makedirs(dst, exist_ok=True)
    for f in os.listdir(f'{WORK}/{m}'):
        if f not in ('rallies.mp4', 'thumbs.npy'): shutil.copy(f'{WORK}/{m}/{f}', dst)
print('total min', round((time.time() - t0) / 60, 1), flush=True)
