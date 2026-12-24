"""Comparisons added after the RECOMB 2027 reviews: protein-level calibration units, other
density-ratio estimators, and the descriptor sets of the ablations."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from protcover.conformal import conformal_sets, weighted_threshold
from protcover.density_ratio import ESTIMATORS, cross_fit_weights, fit_ratio
from protcover.pipeline import DESCRIPTOR_SETS, family_conditional, weighted_hcp


def _nested(rng, n_fam=120):
    """Families of one to four proteins with unequal numbers of variants; continuous scores."""
    fam, prot, p = [], [], 0
    for k in range(n_fam):
        for _ in range(rng.integers(1, 5)):
            n = rng.integers(2, 30)
            fam += [k] * n
            prot += [p] * n
            p += 1
    fam, prot = np.array(fam), np.array(prot)
    label = rng.integers(0, 2, len(fam))
    a = rng.random((len(fam), 2)) + 0.3 * (prot % 3)[:, None]  # scores differ between proteins
    return fam, prot, label, a


def _split(fam, n_folds=5, seed=0):
    rng = np.random.default_rng(seed)
    fams = rng.permutation(np.unique(fam))
    cal, test = np.sort(fams[:80]), np.sort(fams[80:])
    desc = pd.DataFrame({"x": rng.normal(size=len(fams))}, index=np.sort(fams))
    return SimpleNamespace(cal=cal, cal_conf=cal, test=test, n_folds=n_folds, desc=desc,
                           fold=rng.permutation(np.arange(len(test)) % n_folds))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_ratio_estimators_recover_a_known_shift(estimator):
    rng = np.random.default_rng(0)
    x_src, x_tgt = rng.normal(0.0, 1.0, (600, 2)), rng.normal(0.0, 1.0, (600, 2))
    x_tgt[:, 0] += 1.0  # true log ratio: x0 - 0.5
    log_ratio = fit_ratio(x_src, x_tgt, seed=0, estimator=estimator)
    z = rng.normal(0.5, 1.0, (400, 2))
    est = log_ratio(z)
    assert np.isfinite(est).all()
    assert np.corrcoef(est, z[:, 0] - 0.5)[0, 1] > 0.8


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_cross_fitted_weights_are_positive_clipped_and_reproducible(estimator):
    rng = np.random.default_rng(1)
    fit, conf, test = rng.normal(size=(150, 3)), rng.normal(size=(300, 3)), rng.normal(0.4, 1.0, (250, 3))
    fold = np.arange(len(test)) % 5
    w_cal, w_test = cross_fit_weights(fit, conf, test, fold, 20.0, seed=3, estimator=estimator)
    assert w_cal.shape == (5, 300) and w_test.shape == (250,)
    for w in (w_cal, w_test):
        assert np.isfinite(w).all() and (w >= 1 / 20 - 1e-12).all() and (w <= 20 + 1e-12).all()
    again = cross_fit_weights(fit, conf, test, fold, 20.0, seed=3, estimator=estimator)
    assert np.array_equal(w_cal, again[0]) and np.array_equal(w_test, again[1])


def test_default_estimator_is_unchanged_by_the_new_argument():
    rng = np.random.default_rng(2)
    fit, conf, test = rng.normal(size=(120, 2)), rng.normal(size=(200, 2)), rng.normal(0.3, 1.0, (150, 2))
    fold = np.arange(len(test)) % 5
    a = cross_fit_weights(fit, conf, test, fold, 20.0, seed=0)
    b = cross_fit_weights(fit, conf, test, fold, 20.0, seed=0, estimator="logistic")
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_unknown_estimator_is_rejected():
    with pytest.raises(ValueError):
        fit_ratio(np.zeros((5, 1)), np.ones((5, 1)), estimator="nope")


def test_protein_unit_gives_each_protein_weight_one():
    rng = np.random.default_rng(3)
    fam, prot, label, a = _nested(rng)
    split = _split(fam)
    ci, te = np.isin(fam, split.cal), np.isin(fam, split.test)
    ones_c, ones_t = np.ones((split.n_folds, len(split.cal))), np.ones(len(split.test))
    for cc in (False, True):
        by_family = weighted_hcp(split, a, label, fam, 0.1, cc, ones_c, ones_t)
        by_protein = weighted_hcp(split, a, label, fam, 0.1, cc, ones_c, ones_t, unit=prot)
        # With unit ratios these are plain pooling over families and over proteins.
        assert np.array_equal(by_family, conformal_sets(a[ci, label[ci]], label[ci], fam[ci], a[te], 0.1, "family", cc))
        assert np.array_equal(by_protein, conformal_sets(a[ci, label[ci]], label[ci], prot[ci], a[te], 0.1, "family", cc))
        assert not np.array_equal(by_family, by_protein)  # multi-protein families make the two differ
    # The protein-level threshold is the quantile with weight 1 / (variants of the protein).
    y = 1
    k = ci & (label == y)
    n_prot = pd.Series(prot[k]).map(pd.Series(prot[k]).value_counts()).to_numpy()
    q = weighted_threshold(a[k, y], np.ones(k.sum()), 1.0, 0.1, n_prot)[0]
    sets = conformal_sets(a[ci, label[ci]], label[ci], prot[ci], a[te], 0.1, "family", True)
    assert np.array_equal(sets[:, y], a[te][:, y] <= q)


def test_protein_unit_equals_family_unit_when_every_family_is_one_protein():
    rng = np.random.default_rng(4)
    fam, _, label, a = _nested(rng)
    split = _split(fam)
    w_cal = rng.uniform(0.5, 2.0, (split.n_folds, len(split.cal)))
    w_test = rng.uniform(0.5, 2.0, len(split.test))
    relabeled = fam * 7 + 3  # one protein per family, other codes
    assert np.array_equal(weighted_hcp(split, a, label, fam, 0.1, True, w_cal, w_test),
                          weighted_hcp(split, a, label, fam, 0.1, True, w_cal, w_test, unit=relabeled))
    s1, ab1 = family_conditional(split, a, label, fam, 0.1, True, w_cal=w_cal, w_test=w_test)
    s2, ab2 = family_conditional(split, a, label, fam, 0.1, True, w_cal=w_cal, w_test=w_test, unit=relabeled)
    assert np.array_equal(s1, s2) and np.array_equal(ab1, ab2)


def test_conditional_calibration_with_protein_units_and_a_constant_class_is_protein_pooling():
    rng = np.random.default_rng(5)
    fam, prot, label, a = _nested(rng)
    split = _split(fam)
    ci, te = np.isin(fam, split.cal), np.isin(fam, split.test)
    none = pd.DataFrame(index=split.desc.index)  # no feature besides the intercept
    sets, abstain = family_conditional(split, a, label, fam, 0.1, True, feat=none, unit=prot)
    pooled = conformal_sets(a[ci, label[ci]], label[ci], prot[ci], a[te], 0.1, "family", True)
    assert not abstain.any()
    assert (sets == pooled).mean() > 0.999  # equal up to ties at the threshold (scores are continuous)
    by_family, _ = family_conditional(split, a, label, fam, 0.1, True, feat=none)
    assert not np.array_equal(sets, by_family)


def test_leave_one_group_out_descriptor_sets():
    main = set(DESCRIPTOR_SETS["main"])
    for g in ("seq", "depth", "emb"):
        assert set(DESCRIPTOR_SETS[f"main-{g}"]) == main - set(DESCRIPTOR_SETS[g])
    assert DESCRIPTOR_SETS["emb[emb2]"] == ["emb_dist_to_train_alt"]
    alt = DESCRIPTOR_SETS["main[emb2]"]
    assert "emb_dist_to_train_alt" in alt and "emb_dist_to_train" not in alt and len(alt) == len(DESCRIPTOR_SETS["main"])


def test_function_based_families_follow_the_declared_rule():
    """fam_pfam_any links proteins that share a clan, fam_pfam_arch proteins with the same set of
    clans; both keep each sequence family whole, and a protein without domains stays in its own."""
    import sys
    from protcover.config import ROOT
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_pfam_families import build

    fam = pd.DataFrame({"protein_id": list("abcdefg"), "fam_seq": ["a", "a", "c", "d", "e", "f", "g"]})
    sets = [frozenset({"X"}), frozenset(), frozenset({"X", "Y"}), frozenset({"Y"}), frozenset({"X", "Y"}),
            frozenset(), frozenset({"Z"})]
    any_col, arch_col, _ = build(fam, "fam_seq", sets)
    # any shared clan: a (X), b (same sequence family as a), c and e (X, Y), d (Y) chain into one family
    assert list(any_col) == ["a", "a", "a", "a", "a", "f", "g"]
    # same set of clans: only c and e are merged; a and b stay together through their sequence family
    assert list(arch_col) == ["a", "a", "c", "d", "c", "f", "g"]


def test_prott5_preparation_and_resume(tmp_path):
    """The second embedding script maps rare residues to X, separates residues by spaces, and its
    partial results survive a save and reload (an interrupted run resumes from them)."""
    pytest.importorskip("transformers")
    import sys
    from protcover.config import ROOT
    sys.path.insert(0, str(ROOT / "scripts"))
    from embed_prott5 import load_partial, prepare, save_partial

    assert prepare("MAuzOb") == "M A X X X X"
    done = {"NP_2": np.arange(4, dtype=np.float32), "NP_1": np.ones(4, dtype=np.float32)}
    part = tmp_path / "sub" / "part.npz"
    assert load_partial(part) == {}
    save_partial(part, done)
    back = load_partial(part)
    assert sorted(back) == ["NP_1", "NP_2"] and np.array_equal(back["NP_2"], done["NP_2"])
