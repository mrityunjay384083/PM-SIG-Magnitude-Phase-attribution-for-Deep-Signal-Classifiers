"""Insert the extended sanity-check results into the manuscript (all numbers read from JSON)."""
import json, numpy as np
S = json.load(open("results2/sanity2_summary.json"))
T = ["ECG5000", "bonn", "GunPoint"]
POL = ["pm", "mf", "pf", "cd", "gxi", "grad"]
f2 = lambda v: f"{v:.2f}"
full = {t: S[t]["all"] for t in T}
pol_vals = [full[t][k]["abs_med"] for t in T for k in POL]
tig_vals = [full[t]["tig"]["abs_med"] for t in T]
grad_vals = [full[t]["grad"]["abs_med"] for t in T]
pm_vals = [full[t]["pm"]["abs_med"] for t in T]
sgn_all = [full[t][k]["sgn_med"] for t in T for k in POL + ["tig"]]
rho_sp = [full[t]["pm"]["rho_spearman"] for t in T]
rho_d = [full[t]["pm"]["rho_absdiff_med"] for t in T]
dr = {t: S[t]["datarand"] for t in ("ECG5000", "GunPoint")}
dr_rho_d = [dr[t]["pm"]["rho_absdiff_med"] for t in dr]
info_e = S["ECG5000"]["info"]["0"]; info_g = S["GunPoint"]["info"]["0"]
seeds_e = len(S["ECG5000"]["seeds"]); seeds_g = len(S["GunPoint"]["seeds"]); seeds_b = len(S["bonn"]["seeds"])
nsig = {t: S[t]["n_signals"] for t in T}
rng = lambda v: f"{min(v):.2f}--{max(v):.2f}"
rng_signed = lambda v: f"${min(v):.2f}$ to {max(v):.2f}".replace("$-", "$-")

para = (r"\emph{Randomization tests.} We repeated the sanity checks of \cite{adebayo2018sanity} for all methods (Table~\ref{tab:sanity}). "
        r"First, we re-initialized the FCN layer by layer, from the output to the input. "
        r"Second, we trained an FCN on permuted training labels. "
        rf"These models fitted the permuted labels (training accuracy {info_e['datarand_train_acc_on_permuted']:.2f} on ECG5000 and {info_g['datarand_train_acc_on_permuted']:.2f} on GunPoint), and their test accuracies were {info_e['datarand_test_acc']:.2f} and {info_g['datarand_test_acc']:.2f}. "
        rf"All models used the same surrogates. We explained 20 signals per model, with {seeds_e} seeds for ECG5000 and GunPoint and {seeds_b} seed for Bonn. "
        rf"After full randomization, the absolute rankings of time-domain integrated gradients decorrelated (median Spearman {rng(tig_vals)}). "
        rf"The absolute coefficient rankings of all polar methods stayed partly correlated ({rng(pol_vals)}). "
        rf"This also held for the polar gradient ({rng(grad_vals)}), which has no input--baseline factor. "
        r"The persistence is therefore shared by all polar methods and is not specific to PM-SIG. "
        r"By the chain rule, the phase gradient of each coefficient contains its magnitude as a factor for any model, which is one model-independent source of this persistence. "
        rf"In contrast, signed attributions decorrelated for every method (median Spearman between {min(sgn_all):.2f} and {max(sgn_all):.2f}). "
        rf"The per-signal index $\rho$ of PM-SIG also changed: its Spearman correlation with the trained model ranged from {min(rho_sp):.2f} to {max(rho_sp):.2f}, "
        rf"and the median $|\Delta\rho|$ was {rng(rho_d)} after full randomization and {rng(dr_rho_d)} after label permutation. "
        r"Hence $\rho$ and the signs of the attributions depend on the model, whereas absolute coefficient rankings should be read with care.")

table = r"""\begin{table}[!t]
\centering
\caption{Randomization sanity checks. Median Spearman correlation between the absolute coefficient attributions of the trained model and of a fully re-initialized model or a model trained on permuted labels (same surrogates). Signed: the same for signed attributions after full re-initialization (mean over tasks). Proxy: correlation of the trained model's absolute attributions with a model-free map, $|A_k-A'_k|$ and $\overline{|\Delta_k|}(A_k+A'_k)/2$ for the polar methods and $\overline{|x_n-x'_n|}$ for time-domain IG (mean over tasks).}
\label{tab:sanity}
\setlength{\tabcolsep}{2.5pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{3}{c}{Full re-initialization} & \multicolumn{2}{c}{Permuted labels} & & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Method & ECG5000 & Bonn & GunPoint & ECG5000 & GunPoint & Signed & Proxy \\
\midrule
""" + open("paper2/tab_sanity.tex").read() + r"""\bottomrule
\end{tabular}}
\end{table}
"""
e = open("paper2/experiments.tex").read()
a = e.index("Finally, we re-initialized the Bonn FCN layer by layer")
b = e.index("rather than the model.", a) + len("rather than the model.")
e = e[:a].rstrip() + "\n\n" + table + "\n" + para + e[b:]
e = e.replace("Per-signal values depend on the reference spectrum, and the randomization test shows that coefficient rankings are not fully model-specific.",
              "Per-signal values depend on the reference spectrum, and absolute coefficient rankings of all polar methods partly persist under model randomization.")
e = e.replace("The diagnostics used one seed and few signals.",
              "The variance and reference-spectrum diagnostics used one seed and few signals.")
open("paper2/experiments.tex", "w").write(e)
print(para)
