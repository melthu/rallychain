"""Build the 3D rally (reconstruction/rally3d.build: per-flight physics fits joined into one rally) for every match that has a
predicted-stroke csv, and score it with physics checks (no gold used).
python reconstruction/rally3d_all.py <pred_dir> <out_dir> [match ...]
Writes <out_dir>/<match>.pkl (build output, players' feet only), <out_dir>/flights.csv (one row per flight) and
<out_dir>/rallies.csv (one row per rally)."""
import sys, os, time, pickle, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, f'{R}/reconstruction']
import framefeat, camera, rally3d
framefeat.CLOCKFIX = True
NET_Y, NET_H = 6.7, 1.524
def flight_checks(fl, nxt, fps):
    P = np.array(fl['P']); y, z = P[:, 1], P[:, 2]; d = {}
    d['n'] = len(P); d['rms_px'] = fl['rms_px']; d['speed0'] = fl['speed0']; d['z0'] = z[0]; d['apex'] = z.max()
    cr = np.where(np.diff(np.sign(y - NET_Y)) != 0)[0]
    d['crosses'] = len(cr)
    d['net_z'] = float(np.interp(NET_Y, *(y[cr[0]:cr[0] + 2], z[cr[0]:cr[0] + 2]) if y[cr[0]] < y[cr[0] + 1] else (y[cr[0]:cr[0] + 2][::-1], z[cr[0]:cr[0] + 2][::-1]))) if len(cr) else np.nan
    d['under_floor'] = bool((z[1:-1] < -0.05).any())
    d['gap_next'] = float(np.linalg.norm(P[-1] - np.array(nxt['P'][0]))) if nxt is not None else np.nan
    d['dur'] = len(P) / fps
    return d
def one(args):
    pred_dir, out_dir, f = args; m = f[:-4]; FL, RL = [], []
    if not os.path.exists(f'{framefeat.WORK}/{m}/pose.npz'): print('no pose', m, flush=True); return FL, RL
    if True:
        t0 = time.time(); ratio, off = framefeat.clock(m)
        S = pd.read_csv(f'{pred_dir}/{f}'); S['src_frame'] = (S.frame * ratio + off).round().astype(int)
        D, ch = rally3d.build(m, S)
        for r in D['rallies']:
            for fr in r['frames']:
                for p in fr['players']:
                    if p: p.pop('kp', None)
        pickle.dump((D, ch), open(f'{out_dir}/{m}.pkl', 'wb'))
        fps = None
        for r in D['rallies']:
            fps = r['fps']; fls = r['flights']; rows = []
            for k, fl in enumerate(fls):
                nxt = fls[k + 1] if k + 1 < len(fls) else None
                joins = nxt is not None and nxt['i0'] == fl['i0'] + fl['n'] - 1
                d = flight_checks(fl, nxt if joins else None, fps); d.update(match=m, set=r['set'], rally=r['rally'], k=k, i0=fl['i0'], side=fl['side'], last=nxt is None, joins=joins)
                rows.append(d)
            FL += rows
            RL.append(dict(match=m, set=r['set'], rally=r['rally'], hits=len(r['hits']), flights=len(fls),
                           all_joined=all(x['joins'] for x in rows[:-1]) and len(fls) == len(r['hits'])))
        os.makedirs(f'{out_dir}/per_match', exist_ok=True)   # per-match checks too, so a run cut short keeps finished matches
        pd.DataFrame(FL).to_csv(f'{out_dir}/per_match/{m}_flights.csv', index=False); pd.DataFrame(RL).to_csv(f'{out_dir}/per_match/{m}_rallies.csv', index=False)
        print(m, len(D['rallies']), 'rallies', round(time.time() - t0, 1), 's', flush=True)
    return FL, RL
def main(pred_dir, out_dir, only=(), procs=1):
    os.makedirs(out_dir, exist_ok=True); FL, RL = [], []
    jobs = [(pred_dir, out_dir, f) for f in sorted(os.listdir(pred_dir)) if f.endswith('.csv') and (not only or f[:-4] in only)]
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(procs) as pool: res = pool.map(one, jobs, chunksize=1)
    else: res = [one(j) for j in jobs]
    for a, b in res: FL += a; RL += b
    pd.DataFrame(FL).to_csv(f'{out_dir}/flights.csv', index=False); pd.DataFrame(RL).to_csv(f'{out_dir}/rallies.csv', index=False)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2], set(sys.argv[3:]))
