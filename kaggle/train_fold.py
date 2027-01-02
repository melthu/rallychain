"""Kaggle GPU kernel: fine-tune TrackNetV3 on the pseudo-labels of every match outside one held-out fold, then re-run the
tracker (fine-tuned TrackNet + original InpaintNet) on the held-out fold's rally clips.
Inputs: rallychain-code, the prep kernels' outputs (out/tn_ft/<m>.tar), the rc-clips-* datasets (held-out clips).
CFG_INLINE: {"split": "a", "fold": 0, "epochs": 3, "lr": 1e-4, "bs": 16, "val_n": 400, "tag": "tn1"}.
Outputs: out/<tag>_f<fold>.pt (+ .json training log), out/work/<m>/rallies_ball.csv for the held-out matches."""
import os, sys, glob, json, tarfile, subprocess, time, shutil
t0 = time.time()
CFG = dict(dict(split='a', fold=0, epochs=3, lr=1e-4, bs=16, val_n=400, tag='tn1'), **globals().get('CFG_INLINE', {}))
subprocess.run('pip install -q parse 2>&1 | tail -1', shell=True)
W = '/kaggle/working'; ROOT = '/tmp/rallychain'; OUT = f'{W}/out'; os.makedirs(OUT, exist_ok=True)
tarfile.open(glob.glob('/kaggle/input/**/rallychain_code.tgz', recursive=True)[0]).extractall('/tmp')
import pandas as pd
F = pd.read_csv(f'{ROOT}/splits/folds.csv'); TEST = set(pd.read_csv(f'{ROOT}/splits/test_matches.csv').match)
col = f"fold_{CFG['split']}"; held = set(F.match[F[col] == CFG['fold']]); assert not held & TEST
DATA = '/tmp/tn_ft'; os.makedirs(DATA, exist_ok=True)
for t in glob.glob('/kaggle/input/**/tn_ft/*.tar', recursive=True):
    m = os.path.basename(t)[:-4]
    if m in TEST or os.path.exists(f'{DATA}/{m}'): continue
    if os.path.isfile(t): tarfile.open(t).extractall(DATA)
    else: shutil.copytree(glob.glob(f'{t}/**/meta.json', recursive=True)[0].rsplit('/', 1)[0], f'{DATA}/{m}')
have = sorted(m for m in os.listdir(DATA) if os.path.exists(f'{DATA}/{m}/labels.csv'))
train = [m for m in have if m not in held and m in set(F.match)]; val = [m for m in have if m in held]
print('train', len(train), 'val', len(val), flush=True)
TN = f'{ROOT}/data/ext/TrackNetV3'; ck = f"{OUT}/{CFG['tag']}_f{CFG['fold']}.pt"
r = subprocess.run([sys.executable, f'{ROOT}/reconstruction/tn_train.py', '--data', DATA, '--tn', TN, '--train', ','.join(train),
                    '--val', ','.join(val), '--out', ck, '--epochs', str(CFG['epochs']), '--lr', str(CFG['lr']), '--bs', str(CFG['bs']),
                    '--val_n', str(CFG['val_n'])])
print('train rc', r.returncode, 'min', round((time.time() - t0) / 60, 1), flush=True)
shutil.rmtree(DATA, ignore_errors=True)
# re-track the held-out fold with the fine-tuned weights, split over the GPUs
WORK = f'{ROOT}/data/work'; os.makedirs(WORK, exist_ok=True)
for t in glob.glob('/kaggle/input/**/rc-clips-*/**/*.tar', recursive=True) + glob.glob('/kaggle/input/rc-clips-*/*.tar'):
    m = os.path.basename(t)[:-4]
    if m in held and os.path.isfile(t): tarfile.open(t).extractall(WORK)
for d in glob.glob('/kaggle/input/**/rallies.mp4', recursive=True):   # Kaggle may unpack dataset tars itself
    m = os.path.basename(os.path.dirname(d))
    if m in held and not os.path.exists(f'{WORK}/{m}/rallies.mp4'): shutil.copytree(os.path.dirname(d), f'{WORK}/{m}', dirs_exist_ok=True)
ms = sorted(m for m in held if os.path.exists(f'{WORK}/{m}/rallies.mp4'))
for m in ms:
    if os.path.exists(f'{WORK}/{m}/rallies_ball.csv'): os.remove(f'{WORK}/{m}/rallies_ball.csv')
print('retrack', len(ms), 'of', len(held), flush=True)
code = """
import subprocess, sys, time
for m in {lst!r}:
    t = time.time(); c = '{W}/' + m + '/rallies.mp4'
    r = subprocess.run([sys.executable, 'predict.py', '--video_file', c, '--tracknet_file', '{ck}', '--inpaintnet_file', 'ckpts/InpaintNet_best.pt',
                        '--save_dir', '{W}/' + m, '--large_video', '--eval_mode', 'nonoverlap', '--batch_size', '16'], capture_output=True, text=True)
    print('TN', m, r.returncode, round(time.time() - t), r.stderr[-300:] if r.returncode else '', flush=True)
"""
ngpu = int(subprocess.run('nvidia-smi -L | wc -l', shell=True, capture_output=True, text=True).stdout.strip() or 1)
ps = [subprocess.Popen([sys.executable, '-c', code.format(lst=ms[g::ngpu], W=WORK, ck=ck)], cwd=TN,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), TN_FAST='2', TN_GPURESIZE='1')) for g in range(ngpu)]
for p in ps: p.wait()
for m in ms:
    if os.path.exists(f'{WORK}/{m}/rallies_ball.csv'):
        os.makedirs(f'{OUT}/work/{m}', exist_ok=True); shutil.copy(f'{WORK}/{m}/rallies_ball.csv', f'{OUT}/work/{m}/')
print('total min', round((time.time() - t0) / 60, 1), flush=True)
