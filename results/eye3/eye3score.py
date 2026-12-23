"""Score tracks on: (a) visible-shuttle frames of the blind random eye set (eye3), (b) 'out' frames of eyeset/eyeset2.
usage: eye3score.py label:dir_with_<match>.csv_or_pattern ...   pattern contains {m}"""
import sys, json, numpy as np, pandas as pd
S = '/private/tmp/claude-501/s/362201318868/vis'
K = pd.read_csv(f'{S}/eye3/key.csv'); A = {**json.load(open(f'{S}/eye3/ans_a.json')), **json.load(open(f'{S}/eye3/ans_b.json'))}
K['ans'] = [A[f'{i:03d}'] for i in K.id]; V = K[K.ans.str.contains(',')].copy(); V[['x', 'y']] = V.ans.str.split(',', expand=True).astype(float)
import cv2
def mov(r):
    m = cv2.imread(f'{S}/eye3/{r.id:03d}_m.jpg', 0); x, y = int(r.x), int(r.y); return m[max(0, y - 4):y + 5, max(0, x - 4):x + 5].max()
V['flight'] = [mov(r) > 60 for r in V.itertuples()]
O = []
for e in ('eyeset', 'eyeset2'):
    k = pd.read_csv(f'{S}/{e}/key.csv'); a = json.load(open(f'{S}/{e}/answers.json'))
    for r in k.itertuples():
        if a.get(r.name, {}).get(str(r.id)) == 'out': O.append(dict(name=r.name, frame=r.frame))
O = pd.DataFrame(O)
print(f'visible-shuttle frames {len(V)}, in flight {V.flight.sum()} (unsure {sum(K.ans == "?")}), no-shuttle frames {len(O)}')
for arg in sys.argv[1:]:
    lab, pat = arg.split(':', 1); hit = {6: 0, 10: 0}; seen = 0; fp = 0; fl = 0
    for r in V.itertuples():
        T = pd.read_csv(pat.format(m=r.name)).set_index('Frame'); t = T.loc[r.frame]
        if t.Visibility > 0:
            seen += 1; d = np.hypot(t.X - r.x, t.Y - r.y)
            for tol in hit: hit[tol] += d <= tol
            fl += (d <= 6) and r.flight
    for r in O.itertuples():
        T = pd.read_csv(pat.format(m=r.name)).set_index('Frame'); fp += T.loc[r.frame].Visibility > 0
    print(f'{lab:>12}  in flight found {fl}/{V.flight.sum()}   any visible within 6 px {hit[6]}/{len(V)} (10 px {hit[10]}, any detection {seen})   no false shuttle {len(O) - fp}/{len(O)}')
