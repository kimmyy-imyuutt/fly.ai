"""Shared statistics helpers for notebooks (issue #200).

Review rounds kept finding the same statistics problems in notebook PRs:
p-values with no correction across many tests, t-tests on a handful of
samples, blanks run at different seeds from the stimulus, and controls drawn
once. Every notebook wrote its own version of these helpers; this module is
the one place they live now, with the values pinned in ``tests/test_stats.py``.

Conventions:

* Paired differences go through :func:`sign_flip`, an exact sign-flip
  (permutation) test. It assumes nothing about the shape of the differences,
  which is what you want with 16 flies. Exhaustive up to 2**16 sign flips;
  Monte Carlo above that (``seed`` fixes the draws so a notebook re-run
  reports the same p).
* A p-value that decides something (a response is called up/down) is
  Holm-adjusted (:func:`holm`) across the whole family of tests. An
  exploratory ranking reports Benjamini-Hochberg (:func:`bh`) instead.
* A firing probability over N flies gets a Wilson interval (:func:`wilson`),
  from counts, not from a rounded proportion.
* A stimulus is always compared against a blank run at the same seeds on the
  same brain (:func:`paired_runs`), never against a baseline from other noise.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = ["SignFlipResult", "bh", "holm", "paired_runs", "sign_flip", "wilson"]


class SignFlipResult(NamedTuple):
    """Result of :func:`sign_flip`.

    ``mean`` and ``sd`` are the mean and sample SD of the paired deltas as
    given. ``p`` is the two-sided p-value: the fraction of sign assignments
    whose mean is at least as far from zero as the observed one. ``p_min`` is
    the smallest p this test can reach for this n (2 / 2**n exhaustive,
    1 / (n_perm + 1) Monte Carlo) — with 16 flies no p below 2**-15 is
    reachable, however strong the effect looks.
    """

    mean: float
    sd: float
    p: float
    p_min: float


def sign_flip(deltas, n_perm=None, seed=None):
    """Exact paired sign-flip test on ``deltas`` (one difference per fly/seed).

    Exhaustive up to 2**16 flips, Monte Carlo above that. Zero differences
    carry no sign information and are dropped before counting (they still
    count toward the reported mean and SD). Monte Carlo uses the
    Phipson-Smyth +1 correction, so p is never exactly 0.
    """
    d = np.asarray(deltas, dtype=float).ravel()
    mean = float(d.mean()) if d.size else 0.0
    sd = float(d.std(ddof=1)) if d.size > 1 else 0.0
    nz = d[d != 0.0]
    n = nz.size
    if n == 0:
        return SignFlipResult(mean, sd, 1.0, 1.0)
    obs = float(np.abs(nz.sum()))
    tol = 1e-12 * max(1.0, obs)  # the enumerated sums and obs round differently
    if 2 ** n <= 2 ** 16:
        # Exhaustive: n_perm is only used above 2**16 flips, where enumeration is infeasible.
        patterns = np.arange(2 ** n, dtype=np.int64)
        bits = ((patterns[:, None] >> np.arange(n, dtype=np.int64)) & 1).astype(np.int8)
        sums = (1 - 2 * bits) @ nz
        p = float(np.mean(np.abs(sums) >= obs - tol))
        return SignFlipResult(mean, sd, p, 2.0 / 2 ** n)
    n_perm = 100_000 if n_perm is None else int(n_perm)
    if n_perm <= 0:
        raise ValueError("sign_flip: n_perm must be positive")
    rng = np.random.default_rng(seed)
    extreme = 0
    done = 0
    while done < n_perm:
        take = min(10_000, n_perm - done)
        draws = rng.choice(np.array([-1.0, 1.0]), size=(take, n))
        extreme += int(np.count_nonzero(np.abs(draws @ nz) >= obs - tol))
        done += take
    return SignFlipResult(mean, sd, (extreme + 1) / (n_perm + 1), 1.0 / (n_perm + 1))


def _as_pvals(pvals, name):
    p = np.asarray(pvals, dtype=float).ravel()
    if p.size and (np.isnan(p).any() or (p < 0).any() or (p > 1).any()):
        raise ValueError(f"{name}: p-values must be in [0, 1]")
    return p


def holm(pvals):
    """Holm-adjusted p-values, in input order (family-wise error control)."""
    p = _as_pvals(pvals, "holm")
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    ranked = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def bh(pvals):
    """Benjamini-Hochberg-adjusted p-values, in input order (false-discovery control)."""
    p = _as_pvals(pvals, "bh")
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    ranked = np.minimum.accumulate((p[order] * m / (np.arange(m) + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def wilson(k, n, z=1.96):
    """Wilson score interval for ``k`` successes in ``n`` trials.

    ``k`` may be a count or an array of counts (one interval per element).
    Returns ``(lo, hi)``, clipped to [0, 1].
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = float(z)
    if z <= 0:
        raise ValueError("wilson: z must be positive")
    if np.any(n <= 0):
        raise ValueError("wilson: n must be positive")
    if np.any(k < 0) or np.any(k > n):
        raise ValueError("wilson: k must be between 0 and n")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return np.clip(centre - half, 0.0, 1.0), np.clip(centre + half, 0.0, 1.0)


def paired_runs(brain, stim, blank, seeds, steps, readout=None, warm=0, amount=1.0):
    """Run a stimulus and its blank at the same seeds on the same brain.

    ``stim`` / ``blank`` are neuron index arrays (or ``None`` for no
    injection); ``seeds`` is a list of reset seeds, one run per seed;
    ``steps`` is the number of stimulus steps and ``warm`` the rest steps
    before them. Returns ``(stim_rates, blank_rates)``: spike rates in Hz,
    shape ``(n_readout, len(seeds) * brain.batch)`` — one column per fly,
    and column j of the stimulus rates is the same fly as column j of the
    blank rates, because both runs reset to the same seed. ``readout``
    selects the neurons to count (default: all of them).

    A blank run this way can never silently drift onto different noise from
    its stimulus, which is what the old per-notebook ``trial`` + shared
    baseline pattern relied on by convention.
    """
    seeds = list(seeds)
    if not seeds:
        raise ValueError("paired_runs: pass at least one seed")
    steps = int(steps)
    if steps <= 0:
        raise ValueError("paired_runs: steps must be positive")
    warm = int(warm)
    if warm < 0:
        raise ValueError("paired_runs: warm must be non-negative")
    idx = np.arange(brain.n) if readout is None else np.asarray(readout, dtype=int).ravel()
    stim = None if stim is None else np.asarray(stim, dtype=int).ravel()
    blank = None if blank is None else np.asarray(blank, dtype=int).ravel()

    def run_once(target, seed):
        brain.reset(seed)
        for _ in range(warm):
            brain.step()
        counts = np.zeros((idx.size, brain.batch), dtype=np.float64)
        slot = np.full(brain.n, -1, dtype=np.int64)
        slot[idx] = np.arange(idx.size)
        inject = [(target, amount)] if target is not None and target.size else []
        for _ in range(steps):
            fired = brain.step(inject=inject)
            if brain.batch == 1:
                hit = slot[np.asarray(fired).ravel()]
                counts[hit[hit >= 0], 0] += 1
            else:
                for col, f in enumerate(fired):
                    hit = slot[np.asarray(f).ravel()]
                    counts[hit[hit >= 0], col] += 1
        return counts / (steps * brain.dt)

    stim_rates = np.concatenate([run_once(stim, s) for s in seeds], axis=1)
    blank_rates = np.concatenate([run_once(blank, s) for s in seeds], axis=1)
    return stim_rates, blank_rates
