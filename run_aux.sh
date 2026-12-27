# Auxiliary studies on the seed-0 models (run after run_all2.sh)
for m in stft sanity ablation variance; do python aux_studies.py $m; done
