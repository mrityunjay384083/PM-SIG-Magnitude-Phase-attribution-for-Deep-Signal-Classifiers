# Files

Every script is run from the repository root. Scripts write to `results2/` unless stated otherwise.
| File | Purpose |
|---|---|
| `pmsig2.py` | PM-SIG for any linear analysis/synthesis pair (DFT, STFT), antithetic surrogates, interaction term, phase-reliance index, CDIG-polar comparator (Algorithm 1 of the letter) |
| `pmsig.py` | Original DFT implementation (used by the double-precision verification scripts) |
| `model.py` | Circular CNN (exactly circular-shift-invariant), used for Syn-P/Syn-M |
| `model_fcn.py` | Fully convolutional network (Wang et al., IJCNN 2017), zero padding, batch normalization |
| `data.py` | Syn-P/Syn-M/Syn-X/Syn-X2 generators; UCR loader |
| `eval2.py` | Bonn loader, smooth phase-only/magnitude-only distortions, deletion curves, per-signal evaluation |
| `run2.py NAME SEED N_EVAL` | One task and seed → `results2/NAME_sSEED.json` (+ model checkpoint) |
| `run_all2.sh` | All tasks × seeds 0–2 (60 explained signals per seed) |
| `aux_studies.py MODE`, `run_aux.sh` | Reference-spectrum ablation (Limitations of the letter), Monte Carlo variance, randomization check of the seed-0 models, and an STFT extension that is not part of the current letter |
| `run_props_p12.py`, `run_props_shift.py` | Double-precision verification of completeness, the dummy property, and circular-shift invariance (Propositions 1–3) |
| `aggregate2.py`, `tables2.py`, `fig2.py` | `results2/summary2.json` (Table I), LaTeX table bodies, and diagnostic figures that are not used in the letter |
| `sanity2.py TASK SEED N [datarand]`, `run_sanity2.sh` | Randomization sanity checks for all methods (cascading re-initialization; label-permuted models) |
| `aggregate_sanity.py`, `fill_sanity_text.py` | `results2/sanity2_summary.json` and the randomization paragraph of the letter |
| `lrp.py`, `test_lrp.py` | DFT-LRP (LRP through a virtual DFT layer) and its unit tests |
| `eval3.py TASK SEED N [rand] [datarand]`, `run_eval3.sh` | Bin-level deletion (surrogate and zero removal), noise stability, DFT-LRP randomization |
| `context.py TASK SEED` | Distortion tests in the four conditioning contexts (Algorithm 2 of the letter) |
| `aggregate_eval3.py`, `aggregate_context.py`, `tables3.py` | Summaries and the mean ranks of Table III |
| `interaction.py` | Interaction matrix J (integrated cross-Hessian, full or band-level) and the marginal interaction maps |
| `verify_interaction.py` | Analytic checks of the decomposition (additive model: J = 0; linear model: diagonal J; convergence of sum J to I) |
| `run_interaction.py TASK SEED N S R BETA [START]` | J for the explained signals (SoftPlus version of the network) with PM-SIG maps of the ReLU network |
| `aggregate_interaction.py` | `results2/interaction_summary.json` (block shares, off-diagonal share, completeness, smoothing effects) |
| `rank_randomization.py` | Rand. column of Table III (`results2/randomization_ranks.json`) |
| `make_fig_inter.py OUT.pdf` | Figure of the previous version of the letter (PM-SIG maps and interaction matrices for one Syn-X and one GunPoint signal); it also caches the GunPoint matrix (`results2/fig_inter_cache.npz`) that Fig. 1(c) reuses |
| `results2/synthX2_preregistration.md` | Design and metrics of the Syn-X2 pairing test, written before the test was run (`.timestamp`: UTC time and SHA-256 of the file) |
| `run_pairing.py SEED` | Syn-X2 pairing test for one seed: trains the network, then computes J, Integrated Hessians, the cross-Hessian times input, the PM-SIG maps, the marginal interaction maps, I, and band-level corner interactions for 40 signals → `results2/pairing_synthX2_sSEED.npz` |
| `aggregate_pairing.py` | Pre-specified metrics of the pairing test (pairing score T, fraction T > 0.5, total error, Wilcoxon tests) and the labelled exploratory block-sum score → `results2/pairing_summary.json` |
| `verify_pairing.py` | Analytic checks: Integrated Hessians sum to I/2 for a bilinear model; J and Integrated Hessians have zero cross-pair blocks for a model additive across two band pairs → `results2/verify_pairing.json` |
| `fill_pairing.py IN.tex OUT.tex` | Inserts the pairing-test numbers into the LaTeX source |
| `robust_pairing.py SEED MODE` | Post hoc quadrature check (not pre-specified): Integrated Hessians with 256 instead of 64 nodes (20 signals) and J with S = 32 instead of 16 (4 signals) → `results2/robust_pairing_s0_{ih,j32}.json` |
| `make_fig_inter2.py OUT.pdf` | Fig. 1 (J and the product of the PM-SIG maps for one Syn-X2 signal; J for one GunPoint signal) |
| `quickstart.py` | One-minute example: PM-SIG maps and J for one Syn-X2 signal of the shipped seed-0 network |
| `reproduce_all.sh` | Runs every experiment, summary, table, and figure in order |
