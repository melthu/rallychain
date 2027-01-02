"""Run a reconstruction config (CFG overrides) on split A and B x 3 seeds, score with the G6 scorer on the processed matches,
and log each run to the ledger as goal g6. Model names carry the match-set size (e.g. v0@52) so decisions compare like
with like.  python reconstruction/hillclimb.py <model> '<json overrides>' [--decide <incumbent>] [--baseline]"""
import sys, os, json, glob, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f'{ROOT}/reconstruction', ROOT]
import pandas as pd, strokes, evaluate
from rallychain.eval import ledger, accept

def run_all(model, over, seeds=(0, 1, 2), splits=('A', 'B')):
    bad = set(over) - set(strokes.CFG)
    if bad: raise SystemExit(f'unknown stroke setting(s) {sorted(bad)}: known {sorted(strokes.CFG)}')   # a typo must not run as the baseline
    ms = strokes.ready(); strokes.CFG.update(over); G = evaluate.gold_table(); G = G[G.match.isin(ms)]
    for sp in splits:
        for sd in seeds:
            if int(os.environ.get('HC_PROCS', '0')) > 1:   # flight fits and per-match predictions in worker processes (same CSVs)
                import cutcheck; d = cutcheck.run_parallel(sp, sd, f'{model}', ms, over, None, int(os.environ['HC_PROCS']))
            else: d = strokes.run(sp, sd, f'{model}', ms)
            pred = {os.path.basename(f)[:-4]: pd.read_csv(f) for f in glob.glob(f'{d}/*.csv')}
            r = evaluate.score(pred, sp, gold=G)
            ledger.append('run', goal='g6', model=model, split=sp, seed=sd, cfg=dict(strokes.CFG), matches=len(ms),
                          overall={k: v for k, v in r['overall'].items() if isinstance(v, (int, float))}, per_fold=r['per_fold'])
            print(model, sp, sd, round(r['overall']['stroke_f1'], 4), round(r['overall']['landing_median_m'], 3), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('over', nargs='?', default='{}')
    ap.add_argument('--decide'); ap.add_argument('--baseline', action='store_true'); a = ap.parse_args()
    run_all(a.model, json.loads(a.over), seeds=tuple(int(s) for s in os.environ.get('HC_SEEDS', '0,1,2').split(',')), splits=tuple(os.environ.get('HC_SPLITS', 'A,B').split(',')))
    if a.baseline: ledger.append('baseline', goal='g6', model=a.model, note='perception v0 (LightGBM hit/type on TrackNetV3 + YOLO11 pose)')
    if a.decide: print(json.dumps(accept.decide('g6', a.model, a.decide), indent=1, default=float))
