"""pytest tests/test_stats.py -- flybrain.stats helpers (issue #200).

Known values are pinned here, not just self-consistency: the Wilson numbers
are the textbook interval, Holm/BH are hand-computed on three p-values, and
the sign-flip p-values are hand-enumerated. The paired_runs tests run on the
synthetic fixture brain (conftest.py), so they need no MaleCNS download.
"""
import numpy as np
import pytest

from conftest import A, B
from flybrain.stats import bh, holm, paired_runs, sign_flip, wilson


def test_sign_flip_known_values():
    res = sign_flip([1, 2, 3, 4])
    assert res.mean == pytest.approx(2.5)
    assert res.sd == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    # only the all-+ and all-- assignments reach |mean| = 2.5: 2/16
    assert res.p == pytest.approx(0.125)
    assert res.p_min == pytest.approx(0.125)


def test_sign_flip_all_positive_is_most_extreme():
    assert sign_flip([1, 1, 1, 1]).p == pytest.approx(0.125)


def test_sign_flip_zeros_carry_no_sign_information():
    # two nonzero deltas: 2/4 assignments reach the max
    res = sign_flip([0, 0, 1, 1])
    assert res.p == pytest.approx(0.5)
    assert res.p_min == pytest.approx(0.5)


def test_sign_flip_zero_mean_and_all_zero():
    assert sign_flip([1, -1, 1, -1]).p == pytest.approx(1.0)
    res = sign_flip([0, 0, 0])
    assert (res.mean, res.sd, res.p, res.p_min) == (0.0, 0.0, 1.0, 1.0)


def test_sign_flip_monte_carlo_above_2_to_16():
    # 20 flies, all deltas +1: exact p is 2/2**20; Monte Carlo can only estimate it
    res = sign_flip(np.ones(20), n_perm=10_000, seed=0)
    assert res.p <= 5 / 10_001
    assert res.p_min == pytest.approx(1 / 10_001)
    # same seed, same draws
    assert sign_flip(np.ones(20), n_perm=10_000, seed=0).p == res.p
    with pytest.raises(ValueError):
        sign_flip(np.ones(20), n_perm=0)


def test_holm_known_values():
    assert list(holm([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])
    # input order is preserved, not sorted order
    assert list(holm([0.04, 0.01, 0.03])) == pytest.approx([0.06, 0.03, 0.06])
    assert list(holm([])) == []
    assert list(holm([0.5])) == pytest.approx([0.5])


def test_bh_known_values():
    assert list(bh([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.04, 0.04])
    assert list(bh([0.04, 0.01, 0.03])) == pytest.approx([0.04, 0.03, 0.04])
    assert list(bh([])) == []


def test_holm_and_bh_never_shrink_a_p_value():
    rng = np.random.default_rng(0)
    p = rng.random(50)
    # 1e-12 slack: p * m / m can round one ulp below p itself
    assert np.all(holm(p) >= p - 1e-12)
    assert np.all(bh(p) >= p - 1e-12)
    assert np.all(holm(p) >= bh(p) - 1e-12)  # Holm is the more conservative of the two
    with pytest.raises(ValueError):
        holm([0.5, 1.5])
    with pytest.raises(ValueError):
        bh([float("nan")])


def test_wilson_known_values():
    lo, hi = wilson(0, 10)
    assert (lo, hi) == pytest.approx((0.0, 0.27754), abs=1e-4)
    lo, hi = wilson(10, 10)
    assert (lo, hi) == pytest.approx((0.72246, 1.0), abs=1e-4)
    lo, hi = wilson(5, 10)
    assert (lo, hi) == pytest.approx((0.23659, 0.76341), abs=1e-4)
    lo, hi = wilson(16, 32)
    assert (lo, hi) == pytest.approx((0.33631, 0.66369), abs=1e-4)


def test_wilson_takes_arrays_of_counts():
    lo, hi = wilson(np.array([0, 5, 10]), 10)
    assert lo[1] == pytest.approx(0.23659, abs=1e-4)
    assert hi[2] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson(11, 10)
    with pytest.raises(ValueError):
        wilson(5, 0)


def test_paired_runs_empty_stimulus_matches_blank(make_brain):
    """The check the issue asks for: an empty stimulus is its own blank."""
    brain = make_brain()
    stim, blank = paired_runs(brain, None, None, seeds=[0, 1], steps=25)
    assert np.array_equal(stim, blank)
    stim, blank = paired_runs(brain, np.array([], dtype=int), None, seeds=[0], steps=25)
    assert np.array_equal(stim, blank)


def test_paired_runs_a_drives_b(make_brain):
    """A -> B (+0.5, gain 3): A fires every step, B the step after, so over
    5 steps A is 50 Hz and B is 40 Hz; the blank is silent (noise off)."""
    brain = make_brain(noise=False)
    stim, blank = paired_runs(brain, [A], None, seeds=[0], steps=5,
                              readout=[A, B], amount=1.5)
    assert stim.shape == (2, 1)
    assert stim[0, 0] == pytest.approx(50.0)
    assert stim[1, 0] == pytest.approx(40.0)
    assert np.all(blank == 0.0)


def test_paired_runs_batch_and_seeds_pair_columns(make_brain):
    brain = make_brain(noise=False, batch=2)
    stim, blank = paired_runs(brain, [A], None, seeds=[0], steps=5,
                              readout=[B], amount=1.5)
    assert stim.shape == (1, 2)  # one seed x two flies
    assert stim[0, 0] == stim[0, 1] == pytest.approx(40.0)
    brain = make_brain(noise=False)
    stim, blank = paired_runs(brain, [A], None, seeds=[0, 1], steps=5,
                              readout=[B], amount=1.5)
    assert stim.shape == (1, 2)  # two seeds x one fly
    assert np.all(stim == pytest.approx(40.0))


def test_paired_runs_rejects_bad_arguments(make_brain):
    brain = make_brain()
    with pytest.raises(ValueError):
        paired_runs(brain, [A], None, seeds=[], steps=5)
    with pytest.raises(ValueError):
        paired_runs(brain, [A], None, seeds=[0], steps=0)
    with pytest.raises(ValueError):
        paired_runs(brain, [A], None, seeds=[0], steps=5, warm=-1)
