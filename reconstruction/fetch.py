"""Download tuning/canary match videos (720p, video only) into data/videos, never test, keeping the cache under CAP_GB.
python reconstruction/fetch.py [--n 4] [--role tuning]"""
import os, sys, glob, argparse, subprocess, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAP_GB = 4.0
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=4); ap.add_argument('--role', default='tuning'); a = ap.parse_args()
man = pd.read_csv(f'{ROOT}/video/manifest/manifest.csv')
test = set(pd.read_csv(f'{ROOT}/splits/test_matches.csv').match)
man = man[(man.role == a.role) & man.url.notna() & (man.confidence != 'low') & ~man.match.isin(test)]
# a match is done once its rally clip is cut (clip.done) or, for the pre-Dec-21 batch, its clip was kept after features
done = {os.path.basename(p) for p in glob.glob(f'{ROOT}/data/work/*') if os.path.exists(f'{p}/clip.done') or os.path.exists(f'{p}/rallies.mp4')}
# never-processed matches first (round 1 needs them), then re-downloads of the earlier batch
man = man.assign(_old=[os.path.exists(f'{ROOT}/data/work/{m}/features.done') for m in man.match]).sort_values('_old', kind='stable')
got = 0
for r in man.itertuples():
    out = f'{ROOT}/data/videos/{r.match}.mp4'
    if r.match in done or os.path.exists(out) or os.path.exists(f'{ROOT}/data/failed/{r.match}.mp4'): continue
    used = sum(os.path.getsize(p) for p in glob.glob(f'{ROOT}/data/videos/*')) / 1e9
    if used > CAP_GB: print('cache full', used); break
    import time
    for attempt in range(5):  # YouTube bot checks come and go: back off 10, 20, 40, 80 min
        rc = subprocess.run([f'{ROOT}/.venv/bin/yt-dlp', '-q', '--no-progress', '--sleep-requests', '2', *(['--cookies-from-browser', os.environ['YT_COOKIES_BROWSER']] if os.environ.get('YT_COOKIES_BROWSER') else []), '-f', '136/bv*[height<=720][vcodec^=avc1]',
                             '-o', out, r.url]).returncode
        if rc == 0: break
        print(r.match, f'download failed (attempt {attempt + 1}), backing off', flush=True); time.sleep(600 * 2 ** attempt)
    time.sleep(90)
    print(r.match, 'ok' if rc == 0 else f'FAILED {rc}', flush=True)
    got += rc == 0
    if got >= a.n: break
