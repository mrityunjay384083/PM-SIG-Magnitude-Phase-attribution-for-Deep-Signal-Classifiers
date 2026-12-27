# Changelog

## [2.0.0] – 2026-12-28 (resubmitted version of the letter)

### Added
- Interaction matrix J and the marginal interaction maps (`interaction.py`), with analytic checks (`verify_interaction.py`).
- Syn-X task (`data.synth_x`) and the interaction results for Syn-X and GunPoint (`run_interaction.py`, `aggregate_interaction.py`, `make_fig_inter.py`).
- Pre-specified Syn-X2 pairing test (`data.synth_x2`, `run_pairing.py`, `aggregate_pairing.py`, `verify_pairing.py`, `fill_pairing.py`) with its design file and timestamp (`results2/synthX2_preregistration.md`, `.timestamp`), a post hoc quadrature check (`robust_pairing.py`), and Fig. 1 of the letter (`make_fig_inter2.py`).
- Rand. column of Table III (`rank_randomization.py`).
- 28 result files in `results2/` (Syn-X runs and checkpoints, interaction matrices, pairing test, summaries).
- Repository files: `README.md`, `LICENSE`, `CITATION.cff`, `requirements.txt`, `.gitignore`, `quickstart.py`, `reproduce_all.sh`, `data/README.md`, `docs/`.

### Changed
- `data.py`, `run2.py`, and `aggregate2.py` were extended for the new tasks. All 410 entries of `results2/summary2.json` from version 1.0.0 are unchanged; only Syn-X entries were added.

## [1.0.0] – 2026-12-12 (original submission, SPL-50139-2026)
- Code and results for the first version of the letter, distributed as `PM-SIG_code_and_results.zip`.
