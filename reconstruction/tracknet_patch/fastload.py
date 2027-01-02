"""Faster drop-in for Video_IterableDataset + DataLoader in nonoverlap mode (local addition, not upstream).
The main process decodes frames sequentially (frame-accurate); a process pool does the per-frame PIL resize exactly as
Video_IterableDataset.__process__ (bg_mode 'concat'); the median comes from Video_IterableDataset itself.
Yields (indices (B,L,2) long tensor, x (B,(L+1)*3,H,W) float tensor) like the original DataLoader."""
import numpy as np, cv2, torch
from multiprocessing import Pool
from PIL import Image
from utils.general import HEIGHT, WIDTH

_MED = None
def _init(med):
    global _MED; _MED = med

def _proc(imgs):   # imgs: (L,h,w,3) RGB uint8
    fr = [np.moveaxis(np.array(Image.fromarray(im).resize(size=(WIDTH, HEIGHT))), -1, 0) for im in imgs]
    return (np.concatenate([_MED] + fr, 0).astype(np.float32) / 255.)

def batches(video_file, median, seq_len=8, batch_size=16, workers=4):
    cap = cv2.VideoCapture(video_file); seqs, idx = [], []; f_id = 0; done = False
    with Pool(workers, initializer=_init, initargs=(median,)) as pool:
        def flush(seqs, idx):
            xs = pool.map(_proc, seqs, chunksize=max(1, len(seqs) // workers))
            return torch.tensor(np.array(idx)), torch.from_numpy(np.stack(xs))
        pending = None
        while not done:
            fl = []
            while len(fl) < seq_len:
                ok, f = cap.read()
                if not ok: done = True; break
                fl.append(f)
            if not fl: break
            di = [(0, i) for i in range(f_id, f_id + len(fl))]; f_id += len(fl)
            if len(di) < seq_len: di += [(0, f_id - 1)] * (seq_len - len(di)); fl += [fl[-1]] * (seq_len - len(fl))
            seqs.append(np.array(fl)[..., ::-1].copy()); idx.append(di)
            if len(seqs) == batch_size * workers:
                i_all, x_all = flush(seqs, idx); seqs, idx = [], []
                for k in range(0, len(i_all), batch_size): yield i_all[k:k + batch_size], x_all[k:k + batch_size]
        if seqs:
            i_all, x_all = flush(seqs, idx)
            for k in range(0, len(i_all), batch_size): yield i_all[k:k + batch_size], x_all[k:k + batch_size]
    cap.release()


def median_seq(video_file, max_sample_num=1800, device='cpu'):
    """Same frames as Video_IterableDataset.__gen_median__ (every step-th frame from 0), read by sequential grab instead of
    1800 seeks; returns the concat-mode median (3,H,W)."""
    cap = cv2.VideoCapture(video_file); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = n // max_sample_num if n > max_sample_num else 1; fl = []; k = 0
    while True:
        ok = cap.grab()
        if not ok: break
        if k % step == 0:
            _, f = cap.retrieve(); fl.append(f)
        k += 1
    if str(device) == 'cuda':   # same value as np.median (mean of the two middle values)
        X = torch.from_numpy(np.stack(fl)); med = np.zeros(X.shape[1:], np.float32)
        for r in range(0, X.shape[1], 48):
            S = X[:, r:r + 48].to('cuda').sort(0).values.float(); n = S.shape[0]
            med[r:r + 48] = ((S[(n - 1) // 2] + S[n // 2]) / 2).cpu().numpy()
    else:
        med = np.median(fl, 0)
    med = med[..., ::-1]
    med = np.array(Image.fromarray(med.astype('uint8')).resize(size=(WIDTH, HEIGHT)))
    return np.moveaxis(med, -1, 0)


def batches_gpu(video_file, median, seq_len=8, batch_size=16, device='cuda'):
    """Decode on CPU (one thread, frame-accurate), resize on GPU with antialiased bicubic (torch's PIL-matching mode).
    Not bit-identical to PIL; compare base vs fine-tuned models only through the same loader."""
    import torch.nn.functional as Fn, threading, queue
    q = queue.Queue(maxsize=8); med = torch.from_numpy(np.ascontiguousarray(median)).float().to(device) / 255.
    def reader():
        cap = cv2.VideoCapture(video_file); buf = []
        while True:
            ok, f = cap.read()
            if not ok: break
            buf.append(f)
            if len(buf) == seq_len * batch_size: q.put(buf); buf = []
        if buf: q.put(buf)
        q.put(None)
    threading.Thread(target=reader, daemon=True).start(); f_id = 0
    while True:
        buf = q.get()
        if buf is None: break
        n = len(buf); pad = (-n) % seq_len; buf = buf + [buf[-1]] * pad
        X = torch.from_numpy(np.stack(buf)).to(device, non_blocking=True)[..., [2, 1, 0]].permute(0, 3, 1, 2).float()
        X = Fn.interpolate(X, size=(HEIGHT, WIDTH), mode='bicubic', antialias=True, align_corners=False).round().clamp(0, 255) / 255.
        B = X.shape[0] // seq_len; X = X.reshape(B, seq_len * 3, HEIGHT, WIDTH)
        X = torch.cat([med[None].expand(B, -1, -1, -1), X], 1)
        idx = [[(0, min(f_id + b * seq_len + k, f_id + n - 1)) for k in range(seq_len)] for b in range(B)]
        f_id += n
        yield torch.tensor(idx), X
