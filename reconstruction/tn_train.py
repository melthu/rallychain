"""Fine-tune TrackNetV3 (bg_mode concat, seq_len 8) on exported samples (tn_export.py). Runs on Kaggle GPU or locally.
python tn_train.py --data <dir with <match>/...> --tn <TrackNetV3 dir> --train m1,m2 --val m3 --out ckpt.pt [--epochs 4 --lr 1e-4]
Validation reports detection metrics of the base and fine-tuned model on the val matches' labels (Claude's pseudo-labels:
unverified; the real test is downstream stroke F1 / landing on held-out matches)."""
import os, sys, json, time, argparse, numpy as np, cv2, torch
from torch.utils.data import Dataset, DataLoader
H_, W_, SEQ, SIG = 288, 512, 8, 2.5

STATIC = 1.5

class Seqs(Dataset):
    def __init__(self, root, matches, flip=False, mask_static=False):
        self.items, self.flip = [], flip; self.n_masked = 0
        import pandas as pd
        for m in matches:
            d = f'{root}/{m}'; meta = json.load(open(f'{d}/meta.json')); L = pd.read_csv(f'{d}/labels.csv').set_index('frame')
            med = cv2.cvtColor(cv2.imread(f'{d}/median.png'), cv2.COLOR_BGR2RGB)
            for s in meta['starts']:
                fr = list(range(s, s + SEQ)); lab = L.loc[fr]; vis = lab.vis.values.copy()
                if mask_static:   # a pseudo-label that sits still (<= STATIC px from both neighbours) is TrackNet's no-shuttle
                    # phantom (a fixed pixel, ~12% of tracker points) or a resting shuttle: neither is flight, so leave it out of the loss
                    x, y = lab.x.values.astype(float), lab.y.values.astype(float); pos = vis > 0
                    dp = np.r_[np.inf, np.hypot(np.diff(x), np.diff(y))]; dn = np.r_[dp[1:], np.inf]
                    okp = np.r_[False, pos[:-1]]; okn = np.r_[pos[1:], False]
                    st = pos & ((okp & (dp <= STATIC)) | ~okp) & ((okn & (dn <= STATIC)) | ~okn) & (okp | okn)
                    vis[st] = -1; self.n_masked += int(st.sum())
                self.items.append((d, med, fr, lab.x.fillna(0).values, lab.y.fillna(0).values, vis))
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        d, med, fr, x, y, v = self.items[k]
        ims = [med] + [cv2.cvtColor(cv2.imread(f'{d}/f/{f}.jpg'), cv2.COLOR_BGR2RGB) for f in fr]
        X = np.concatenate([np.moveaxis(im, -1, 0) for im in ims], 0).astype(np.float32) / 255
        x = x.copy()
        if self.flip and np.random.rand() < .5: X = X[:, :, ::-1].copy(); x = np.where(v > 0, W_ - 1 - x, 0)
        return torch.from_numpy(X), torch.tensor(np.c_[x, y, v], dtype=torch.float32)

_GRID = {}
def heat(lab, dev):
    """Disk heatmaps (radius SIG) built on the device from (B, SEQ, 3) labels: cheaper than on the CPU workers."""
    if dev not in _GRID: _GRID[dev] = torch.meshgrid(torch.arange(H_, device=dev), torch.arange(W_, device=dev), indexing='ij')
    yy, xx = _GRID[dev]; lab = lab.to(dev); x, y, v = lab[..., 0, None, None], lab[..., 1, None, None], lab[..., 2, None, None]
    return (((yy - y) ** 2 + (xx - x) ** 2 <= SIG ** 2) & (v > 0)).float()

def wbce(p, y, m=None):
    """m: (B, SEQ) mask of frames with a known label (vis >= 0); unlabelled frames (vis = -1, tn_export_hard.py) are left out."""
    p = p.clamp(1e-7, 1 - 1e-7); l = -((1 - p) ** 2 * y * torch.log(p) + p ** 2 * (1 - y) * torch.log(1 - p))
    if m is None: return l.mean()
    m = m.to(l.device, l.dtype)[..., None, None]; return (l * m).sum() / (m.sum() * l.shape[-1] * l.shape[-2]).clamp(min=1)

@torch.no_grad()
def evaluate(model, dl, dev, tol=4.0):
    model.eval(); c = dict(tp=0, fp=0, fn=0, tn=0, err=[])
    for X, lab in dl:
        P = model(X.to(dev)).float().cpu().numpy()
        for b in range(len(P)):
            for i in range(SEQ):
                h = P[b, i]; x, y, v = lab[b, i].numpy(); det = h.max() > .5
                if v < 0: continue
                if det:
                    _, th = cv2.threshold((h > .5).astype(np.uint8), 0, 1, cv2.THRESH_BINARY)
                    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); bx = max((cv2.boundingRect(q) for q in cs), key=lambda r: r[2] * r[3])
                    px, py = bx[0] + bx[2] / 2, bx[1] + bx[3] / 2
                if v and det:
                    e = np.hypot(px - x, py - y); c['err'].append(e); c['tp' if e <= tol else 'fp'] += 1
                elif v and not det: c['fn'] += 1
                elif not v and det: c['fp'] += 1
                else: c['tn'] += 1
    e = np.array(c.pop('err')); n = sum(c.values()); tp, fp, fn = c['tp'], c['fp'], c['fn']
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return dict(acc=(tp + c['tn']) / max(n, 1), precision=pr, recall=rc, f1=2 * pr * rc / max(pr + rc, 1e-9),
                med_err_px512=float(np.median(e)) if len(e) else None, n=n, **c)

def main():
    ap = argparse.ArgumentParser()
    for a in ['--data', '--tn', '--train', '--val', '--out']: ap.add_argument(a)
    ap.add_argument('--epochs', type=int, default=4); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--ckpt', default=None); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--device', default=None); ap.add_argument('--val_n', type=int, default=0)
    ap.add_argument('--hard', default=None); ap.add_argument('--hard_rep', type=int, default=1)
    ap.add_argument('--mask_static', type=int, default=0); a = ap.parse_args()
    sys.path.insert(0, a.tn); from utils.general import get_model
    dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    dev = a.device or dev
    ck = torch.load(a.ckpt or f'{a.tn}/ckpts/TrackNet_best.pt', map_location='cpu', weights_only=False)
    model = get_model('TrackNet', 8, 'concat'); model.load_state_dict(ck['model']); model.to(dev)
    net = torch.nn.DataParallel(model) if dev == 'cuda' and torch.cuda.device_count() > 1 else model
    tr = Seqs(a.data, a.train.split(','), flip=True, mask_static=a.mask_static); va = Seqs(a.data, a.val.split(','), mask_static=a.mask_static)
    print('static labels masked: train', tr.n_masked, 'val', va.n_masked, flush=True)
    if a.limit: tr.items, va.items = tr.items[:a.limit], va.items[:a.limit]
    if a.hard:   # eye-labelled hard sequences of training matches only, repeated hard_rep times
        hm = [m for m in os.listdir(a.hard) if m in set(a.train.split(','))]; hs = Seqs(a.hard, hm, flip=True)
        tr.items += hs.items * a.hard_rep; print('hard', hm, len(hs.items), 'x', a.hard_rep, flush=True)
        dh = DataLoader(hs, a.bs, num_workers=os.cpu_count())
    if a.val_n and len(va.items) > a.val_n: va.items = [va.items[i] for i in np.linspace(0, len(va.items) - 1, a.val_n).astype(int)]
    dl = DataLoader(tr, a.bs, shuffle=True, num_workers=os.cpu_count(), drop_last=True, persistent_workers=True); dv = DataLoader(va, a.bs, num_workers=os.cpu_count())
    log = dict(train=a.train, val=a.val, n_train=len(tr), n_val=len(va), base=evaluate(net, dv, dev)); print('base', log['base'], flush=True)
    if a.hard: log['base_hard'] = evaluate(net, dh, dev); print('base_hard (train eye labels + verified no-shuttle)', log['base_hard'], flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr); scaler = torch.amp.GradScaler(enabled=dev == 'cuda'); log['epochs'] = []
    for ep in range(a.epochs):
        model.train(); t = time.time(); ls = []
        for X, lab in dl:
            with torch.autocast(device_type='cuda', enabled=dev == 'cuda'):
                loss = wbce(net(X.to(dev, non_blocking=True)).float(), heat(lab, dev), lab[..., 2] >= 0)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); ls.append(loss.item())
        ev = evaluate(net, dv, dev); log['epochs'].append(dict(ep=ep, loss=float(np.mean(ls)), sec=time.time() - t, val=ev)); print(log['epochs'][-1], flush=True)
        ck2 = dict(ck); ck2['model'] = model.state_dict(); ck2['param_dict'] = dict(ck['param_dict'], finetune=dict(train=a.train, ep=ep, lr=a.lr))
        torch.save(ck2, a.out)
    if a.hard: log['final_hard'] = evaluate(net, dh, dev); print('final_hard', log['final_hard'], flush=True)
    json.dump(log, open(a.out + '.json', 'w'), indent=1, default=float)

if __name__ == '__main__': main()
