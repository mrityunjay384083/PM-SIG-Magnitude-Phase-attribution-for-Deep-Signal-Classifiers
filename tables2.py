"""LaTeX table bodies for the revised letter, generated from results2/summary2.json."""
import json
S = json.load(open("results2/summary2.json"))
LAB = {"synthP": "Syn-P", "synthM": "Syn-M", "ECG5000": "ECG5000", "bonn": "Bonn EEG", "GunPoint": "GunPoint"}
ORDER = ["synthP", "synthM", "ECG5000", "bonn", "GunPoint"]
ms = lambda a, d=2: f"{a[0]:.{d}f}$\\pm${a[1]:.{d}f}"
rows = []
for nm in ORDER:
    s = S[nm]
    acc = f"{s['acc'][0]:.3f}" if nm != "bonn" else f"{s['acc'][0]:.3f} ({s['bacc'][0]:.3f})"
    if nm == "ECG5000":
        acc = f"{s['acc'][0]:.3f} ({s['bacc'][0]:.3f})"
    rows.append(f"{LAB[nm]} & {acc} & {s['acc_ps'][0]:.2f} & {s['acc_mr'][0]:.2f} & {ms(s['rho'])} & "
                f"{s['inter_med'][0]:.2f} & {s['conflict'][0]:.2f} & {ms(s['ordgap'])} & {100*s['ce_med'][0]:.2f} \\\\")
open("paper2/tab_main.tex", "w").write("\n".join(rows) + "\n")
M = ["pmsig", "mfirst", "pfirst", "cdig", "gxi"]
rows = []
for nm in ORDER:
    s = S[nm]
    ext = " & ".join(f"{s['extpool_'+k][0]:.2f}" for k in M)
    dl = " & ".join(f"{s['del_'+k][0]:.2f}" for k in M)
    rows.append(f"{LAB[nm]} & {ext} & {dl} \\\\")
open("paper2/tab_ext.tex", "w").write("\n".join(rows) + "\n")
print(open("paper2/tab_main.tex").read()); print(open("paper2/tab_ext.tex").read())
