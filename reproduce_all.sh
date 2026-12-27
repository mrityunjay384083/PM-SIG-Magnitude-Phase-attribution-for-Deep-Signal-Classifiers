#!/usr/bin/env bash
# Reproduces every result of the letter, in order. Several hours on two CPU cores.
# Set the data locations first (see data/README.md), for example:
#   export BONN_DIR=/path/to/bonn_eeg ECG5000_DIR=/path/to/ecg5000
# run2.py retrains the networks and overwrites the checkpoints in results2/.
# run_pairing.py reuses results2/model_synthX2_sSEED.pkl if present (delete it to retrain),
# and the figure scripts reuse results2/fig_inter_cache.npz and results2/fig_inter2_cache.npz.
set -euo pipefail
export BONN_DIR="${BONN_DIR:-data/bonn_eeg}" ECG5000_DIR="${ECG5000_DIR:-data/ecg5000}"

# 1) Training, explanations, and Table I (about 3 h)
bash run_all2.sh
for s in 0 1 2; do python run2.py synthX "$s" 60; done
python aggregate2.py
python tables2.py

# 2) Auxiliary studies, randomization checks, bin deletion, noise stability, and contexts (about 3 h)
bash run_aux.sh
bash run_sanity2.sh
bash run_eval3.sh
for t in synthP synthM ECG5000 GunPoint bonn; do for s in 0 1 2; do python context.py "$t" "$s"; done; done
python aggregate_sanity.py
python aggregate_context.py
python aggregate_eval3.py
python tables3.py

# 3) Verification of the propositions (Section III-B)
python run_props_p12.py
python run_props_shift.py
python verify_interaction.py
python verify_pairing.py

# 4) Interaction matrices for Syn-X and GunPoint, and the Rand. column of Table III (about 35 min)
python run_interaction.py synthX 0 60 16 4 10
python run_interaction.py GunPoint 0 15 16 2 50 0
python run_interaction.py GunPoint 0 45 16 2 50 30
python aggregate_interaction.py
python rank_randomization.py
python make_fig_inter.py fig_inter_v11.pdf

# 5) Pre-specified Syn-X2 pairing test, Table II, and Fig. 1 (about 50 min)
for s in 0 1 2; do python run_pairing.py "$s"; done
python aggregate_pairing.py
python make_fig_inter2.py fig_inter.pdf

# 6) Post hoc quadrature check (not pre-specified)
python robust_pairing.py 0 ih
python robust_pairing.py 0 j32
