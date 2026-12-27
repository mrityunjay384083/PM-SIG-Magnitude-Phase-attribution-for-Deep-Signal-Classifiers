# Syn-X2 pairing test: pre-specified design (written before any Syn-X2 data, model or result existed)

Purpose: test whether a method can tell WHICH magnitude band interacts with WHICH phase band when
two magnitude-phase pairs are active in the same output. Marginal maps cannot do this by design.

## Data (data.synth_x2)
- N = 256 samples, K = 129 DFT bins. Four bands with Gaussian envelopes (standard deviation 4 bins):
  A (magnitude, pair 1) centre 16; D (phase, pair 2) centre 36; C (phase, pair 1) centre 56;
  B (magnitude, pair 2) centre 76.
- Band sets used by the metrics: centre +/- 9 bins, i.e. A = 7-25, D = 27-45, C = 47-65, B = 67-85.
- The swapped pairs (A,D) and (B,C) are 20 bins apart; the true pairs (A,C) and (B,D) are 40 bins
  apart. Any bias towards coupling neighbouring bins therefore works against correct pairing.
- Magnitude bands: amplitude 0.35 (low) or 1.0 (high), times U(0.9, 1.1), uniform random phase.
- Phase bands: amplitude U(0.9, 1.1); phase coherent (pulse at a random time, linear phase plus
  N(0, 0.3^2) jitter, independent for C and D) or uniform random.
- White noise 0.05 x signal standard deviation; mean removed; one global scale (training s.d.).
- s1 = +1 if (A high) XOR (C coherent), else -1; s2 likewise for (B, D).
  Label y ~ Bernoulli(sigmoid(3 (s1 + s2))). The Bayes log-odds 3(s1 + s2) is a sum of a term in
  (A magnitude, C phase) and a term in (B magnitude, D phase); it has no A-D or B-C interaction.
  Bayes accuracy is about 0.75 by construction.
- Training set 4000 signals (seed 100 + s), test set 1000 signals (seed 900 + s), s = 0, 1, 2.

## Model and output
- Same circular CNN and training protocol as Syn-X (60 epochs, batch 64, AdamW 1e-3).
- Explained output: log-odds of the predicted class, z_c - z_c', of the SoftPlus version of the
  network (beta = 10, as for Syn-X); the class c is predicted by that network. The log-odds is
  the output that the training loss identifies, and the ground truth is defined for it.
- Validity checks: (i) agreement of predictions with the Bayes decision on test signals with
  s1 + s2 != 0 should be at least 0.9; if not, all seeds are retrained with 120 epochs and this
  is reported. (ii) Band-level corner interactions of the explained network (4 forward passes per
  band pair, other bands at the signal and at the baseline) give a network-level reference T_net.

## Explained signals
- Test signals with C and D both coherent; the first 10 for each (A low/high, B low/high)
  combination: 40 signals per seed, 120 in total.
- Baseline: mean training magnitude; R = 4 antithetic uniform phase surrogates (PRNGKey(2000 + i)).

## Methods (all on the same SoftPlus network, output and surrogates)
1. Interaction matrix J (S = 16 midpoint rule, as for Syn-X).
2. Integrated Hessians on polar coordinates: magnitude-phase block 2*Gamma_{A,phi} on the straight
   path from (A', phi') to (A, phi' + Delta); 64-node Gauss-Legendre rule in u with weight -u ln u.
3. Local cross-Hessian times input: delta_k * d2g/dA_k dphi_l (A, phi) * Delta_l.
4. Product of PM-SIG maps: |m| |p|^T (32-node rule).
5. Product of the marginal interaction maps: |iota^M| |iota^P|^T.

## Metrics
- Primary: pairing score T = (|X|_AC + |X|_BD) / (|X|_AC + |X|_BD + |X|_AD + |X|_BC), where |X|_RQ
  is the sum of absolute entries of the method's matrix over rows R (magnitude) and columns Q
  (phase). Chance level 0.5; perfect pairing 1.
- Secondary: fraction of signals with T > 0.5.
- Property: agreement of each matrix total with the magnitude-phase interaction I (four forward
  passes): aggregate relative error sum|S - I| / sum|I| and least-squares slope through the origin.
- Tests: two-sided Wilcoxon signed-rank test on T over the 120 signals, J against each comparator.
  Per-seed means are also reported.

## Reporting rule
All methods, seeds and metrics are reported as obtained. No data, setting or metric is changed
after results are seen.
