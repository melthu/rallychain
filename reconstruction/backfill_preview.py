"""Previews for matches processed before preview.py existed: re-download, re-cut the same windows, render, delete."""
import os, sys, subprocess, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f'{ROOT}/reconstruction', f'{ROOT}/video']
import windows, preview
man = pd.read_csv(f'{ROOT}/video/manifest/manifest.csv').set_index('match')
for m in sorted(os.listdir(f'{ROOT}/data/work')):
    W = f'{ROOT}/data/work/{m}'
    if not os.path.exists(f'{W}/features.done') or os.path.exists(f'{ROOT}/data/checks/preview/{m}.mp4'): continue
    tmpv = f'{ROOT}/data/tmp_{m}.mp4'
    if not os.path.exists(f'{W}/rallies.mp4'):
        rc = subprocess.run([f'{ROOT}/.venv/bin/yt-dlp', '-q', '--no-progress', '-f', '136/bv*[height<=720][vcodec^=avc1]', '-o', tmpv, man.loc[m, 'url']]).returncode
        if rc: print(m, 'download failed'); continue
        fm = pd.read_csv(f'{W}/framemap.csv'); g = (fm.src_frame.diff() != 1).cumsum()
        Wn = fm.groupby(g).agg(set=('set', 'first'), rally=('rally', 'first'), f0=('src_frame', 'min'), f1=('src_frame', 'max')).reset_index(drop=True)
        windows.cut(tmpv, Wn, f'{W}/rallies.mp4', f'{W}/framemap_check.csv'); os.remove(tmpv); made = True
    else: made = False
    preview.run(m); print(m, 'preview ok', flush=True)
    if made: os.remove(f'{W}/rallies.mp4'); os.remove(f'{W}/framemap_check.csv')
