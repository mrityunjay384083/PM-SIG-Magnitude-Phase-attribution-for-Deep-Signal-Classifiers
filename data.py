"""Controlled synthetic tasks and UCR loaders."""
import numpy as np


def _envelope(rng, K, c, w):
    k = np.arange(K)
    return np.exp(-0.5 * ((k - c * K) / (w * K)) ** 2)


def synth_task(task, n_samples, N=256, seed=0, noise=0.05):
    """task 'P': classes share the magnitude-generating law and differ only in phase
                 (class 1: coherent pulse = linear phase + jitter; class 0: uniform phase).
       task 'M': classes share the phase law (uniform random) and differ only in the
                 spectral-envelope centre (magnitude)."""
    rng = np.random.default_rng(seed)
    K = N // 2 + 1
    X = np.zeros((n_samples, N), np.float32)
    y = rng.integers(0, 2, n_samples)
    k = np.arange(K)
    for i in range(n_samples):
        if task == "P":
            c = rng.uniform(0.10, 0.40)
        else:
            c = rng.uniform(0.10, 0.20) if y[i] == 0 else rng.uniform(0.25, 0.35)
        w = rng.uniform(0.03, 0.08)
        A = _envelope(rng, K, c, w)
        if task == "P" and y[i] == 1:
            tau = rng.integers(0, N)
            Phi = -2 * np.pi * k * tau / N + rng.normal(0, 0.3, K)
        else:
            Phi = rng.uniform(-np.pi, np.pi, K)
        A[0] = 0.0
        if N % 2 == 0:
            A[-1] = 0.0
        x = np.fft.irfft(A * np.exp(1j * Phi), n=N)
        x = x + noise * x.std() * rng.normal(size=N)
        X[i] = (x - x.mean()) / (x.std() + 1e-8)
    return X, y


def load_ucr(name):
    from sktime.datasets import load_UCR_UEA_dataset
    out = []
    for s in ("train", "test"):
        X, y = load_UCR_UEA_dataset(name, split=s, return_X_y=True, return_type="numpy3D")
        out.append((X[:, 0, :].astype(np.float32), y))
    (Xtr, ytr), (Xte, yte) = out
    cls = np.unique(np.concatenate([ytr, yte]))
    m = {c: i for i, c in enumerate(cls)}
    ytr = np.array([m[c] for c in ytr]); yte = np.array([m[c] for c in yte])
    # per-series z-normalisation (UCR convention)
    zn = lambda X: (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    return zn(Xtr), ytr, zn(Xte), yte, len(cls)


def synth_x(n_samples, N=256, seed=0, noise=0.05, c1=0.12, w1=0.03, c2=0.40, w2=0.04,
            lo=0.35, hi=1.0):
    """Cross-band task 'X': the label couples the magnitude of one band with the phase of
    another. Band B1 (centre c1, width w1, random phase) has a low or a high amplitude; band B2
    (centre c2, width w2, class-independent magnitude) has either a coherent phase (a pulse at
    a random time: linear phase + N(0, 0.3^2) jitter) or a uniform random phase.
    Label = (B1 high) XOR (B2 coherent), so neither band alone carries information and the
    logit must depend on the interaction of B1 magnitude and B2 phase.
    Signals are mean-free and NOT normalised individually (the caller applies one global
    scale), so the B2 magnitude stays class-independent. Returns X, y, (high, coherent)."""
    rng = np.random.default_rng(seed)
    K = N // 2 + 1
    k = np.arange(K)
    X = np.zeros((n_samples, N), np.float32)
    high = rng.integers(0, 2, n_samples); coh = rng.integers(0, 2, n_samples)
    for i in range(n_samples):
        a1 = (hi if high[i] else lo) * rng.uniform(0.9, 1.1)
        A1 = a1 * _envelope(rng, K, c1, w1)
        A2 = rng.uniform(0.9, 1.1) * _envelope(rng, K, c2, w2)
        P1 = rng.uniform(-np.pi, np.pi, K)
        if coh[i]:
            tau = rng.integers(0, N)
            P2 = -2 * np.pi * k * tau / N + rng.normal(0, 0.3, K)
        else:
            P2 = rng.uniform(-np.pi, np.pi, K)
        C = A1 * np.exp(1j * P1) + A2 * np.exp(1j * P2)
        C[0] = 0.0
        if N % 2 == 0:
            C[-1] = 0.0
        x = np.fft.irfft(C, n=N)
        x = x + noise * x.std() * rng.normal(size=N)
        X[i] = x - x.mean()
    return X, (high ^ coh).astype(int), (high, coh)


def synth_x2(n_samples, N=256, seed=0, noise=0.05, cA=16, cD=36, cC=56, cB=76, sd=4.0,
             lo=0.35, hi=1.0, gain=3.0):
    """Two-pair cross-band task 'X2' with a known interaction structure.
    Bands A and B (magnitude bands, uniform random phase) have a low or a high amplitude; bands
    C and D (phase bands, class-independent magnitude) have a coherent phase (a pulse at a random
    time: linear phase + N(0, 0.3^2) jitter, independent per band) or a uniform random phase.
    With s1 = +1 if (A high) XOR (C coherent), else -1, and s2 likewise for (B, D), the label is
    drawn as y ~ Bernoulli(sigmoid(gain * (s1 + s2))). The Bayes log-odds is a sum of a term in
    (A magnitude, C phase) and a term in (B magnitude, D phase), so it has no A-D or B-C
    interaction. The swapped pairs (A, D) and (B, C) are closer in frequency (20 bins) than the
    true pairs (A, C) and (B, D) (40 bins). Bayes accuracy is about 0.75.
    Centres and the envelope standard deviation are in DFT bins. Signals are mean-free and NOT
    normalised individually. Returns X, y, info (dict of hA, hB, cohC, cohD, s1, s2)."""
    rng = np.random.default_rng(seed)
    K = N // 2 + 1
    k = np.arange(K)
    env = lambda c: np.exp(-0.5 * ((k - c) / sd) ** 2)
    hA, hB, cohC, cohD = (rng.integers(0, 2, n_samples) for _ in range(4))
    s1 = np.where(hA ^ cohC, 1, -1)
    s2 = np.where(hB ^ cohD, 1, -1)
    y = (rng.uniform(size=n_samples) < 1.0 / (1.0 + np.exp(-gain * (s1 + s2)))).astype(int)
    X = np.zeros((n_samples, N), np.float32)

    def phase(coh):
        if coh:
            tau = rng.integers(0, N)
            return -2 * np.pi * k * tau / N + rng.normal(0, 0.3, K)
        return rng.uniform(-np.pi, np.pi, K)

    for i in range(n_samples):
        C = np.zeros(K, complex)
        for h, c in ((hA[i], cA), (hB[i], cB)):
            a = (hi if h else lo) * rng.uniform(0.9, 1.1)
            C += a * env(c) * np.exp(1j * rng.uniform(-np.pi, np.pi, K))
        for coh, c in ((cohC[i], cC), (cohD[i], cD)):
            C += rng.uniform(0.9, 1.1) * env(c) * np.exp(1j * phase(coh))
        C[0] = 0.0
        if N % 2 == 0:
            C[-1] = 0.0
        x = np.fft.irfft(C, n=N)
        x = x + noise * x.std() * rng.normal(size=N)
        X[i] = x - x.mean()
    return X, y, dict(hA=hA, hB=hB, cohC=cohC, cohD=cohD, s1=s1, s2=s2)
