"""Pick the 8 canary matches (Dec 17 spec): out of CV and training, checked every 10 accepted changes.

Stratified men's/women's x year, roughly proportional to the 80 dev matches; never from the
matches review batches use (CV fold 0 under the original folds); at most 2 per old fold; matches
with a YouTube video preferred. Writes splits/canary_matches.csv.
"""
import sys, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
from rallychain.tasks import dev_strokes  # noqa: E402
from videos import video_urls  # noqa: E402

QUOTA = [  # (years, womens, n) ~ proportional to the 80: men 2018-20 20, men 2021 13, men 2022 19, women 2021 11, women 2022 17
    (("2018", "2019", "2020"), False, 2), (("2021",), False, 1), (("2022",), False, 2),
    (("2021",), True, 1), (("2022",), True, 2)]
REVIEW_FOLD = 0

f = pd.read_csv("splits/legacy/cv_folds_80.csv"); f["year"] = f.date.str[:4]
vids = video_urls(dev_strokes())
f["video"] = f.match.isin(vids)
pool = f[(f.fold != REVIEW_FOLD) & f.video]
rng = np.random.default_rng(1217); picked = []
for years, w, n in QUOTA:
    c = pool[pool.year.isin(years) & (pool.womens == w) & ~pool.match.isin(picked)]
    for i in rng.permutation(c.index):
        fold_ct = f[f.match.isin(picked)].fold.value_counts()
        if fold_ct.get(c.at[i, "fold"], 0) >= 2:
            continue
        picked.append(c.at[i, "match"])
        if sum(c.match.isin(picked)) == n:
            break
out = f[f.match.isin(picked)][["match", "date", "womens"]].sort_values("date")
out.to_csv("splits/canary_matches.csv", index=False)
print(out.to_string(index=False)); print(len(out))
