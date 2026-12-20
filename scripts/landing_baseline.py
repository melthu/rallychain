"""Context-free landing reference: for each shot type, a 3-Gaussian mixture of where that type
lands (hitter frame), fit on the training folds. Scored like the networks: NLL of the true landing
given the true type (court units), and median error of the mixture mean."""
import json, os, sys
import numpy as np
from sklearn.mixture import GaussianMixture
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rallychain.data import N_TYPES
from rallychain.nn.seq import SX, SY, add_frames
from rallychain.tasks import dev_strokes

d = add_frames(dev_strokes())
t = d[d.is_target & d.landing_u.notna()]
X = np.stack([(t.landing_u * SX).to_numpy(), (t.landing_v * SY).to_numpy()], 1)  # court units
nll = np.zeros(len(t)); err = np.zeros(len(t))
for f in range(5):
    for k in range(N_TYPES):
        tr = ((t.fold != f) & (t.y == k)).to_numpy(); te = ((t.fold == f) & (t.y == k)).to_numpy()
        if te.sum() == 0:
            continue
        g = GaussianMixture(3, covariance_type="diag", reg_covar=15.0 ** 2, random_state=0).fit(X[tr])
        nll[te] = -g.score_samples(X[te])
        mean = (g.weights_[:, None] * g.means_).sum(0)
        err[te] = np.linalg.norm(X[te] - mean, axis=1) * 2
r = dict(model="landing_type_only_gmm", land_nll=float(nll.mean()), land_med_cm_truetype=float(np.median(err)))
print(json.dumps(r))
with open("results/nn_metrics.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
