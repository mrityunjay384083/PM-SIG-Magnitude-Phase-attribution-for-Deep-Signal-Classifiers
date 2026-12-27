"""Mean rank of the six compared methods in the five randomization settings (full re-initialization
on ECG5000, Bonn, GunPoint; label permutation on ECG5000, GunPoint). Lower median Spearman
correlation of absolute attributions with the trained model = more model-dependent = better
(rank 1). Ties get the average rank. Writes results2/randomization_ranks.json."""
import json, numpy as np
from scipy.stats import rankdata
s = json.load(open("results2/sanity2_summary.json")); e = json.load(open("results2/eval3_summary.json"))
meth = ["pm", "mf", "pf", "cd", "gxi", "lrp"]
settings = [("ECG5000", "all"), ("bonn", "all"), ("GunPoint", "all"), ("ECG5000", "datarand"), ("GunPoint", "datarand")]
R = []
for t, lab in settings:
    v = [s[t][lab][k]["abs_med"] if k != "lrp" else e[t][f"lrp_rand_{lab}"]["abs_med"] for k in meth]
    R.append(rankdata(v))
R = np.array(R)
out = {k: float(R[:, i].mean()) for i, k in enumerate(meth)}
json.dump(dict(settings=settings, ranks=R.tolist(), mean_rank=out), open("results2/randomization_ranks.json", "w"), indent=1)
print({k: round(v, 2) for k, v in out.items()}); print(R)
