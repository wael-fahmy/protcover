"""Per-split machinery shared by the outer evaluation and the inner tuning split.

Method names
  B1_split    variant-level split conformal (cc=True: class-conditional, i.e. B2)
  B3_pool     family-level pooling = hierarchical conformal prediction (ProtCOVER (i))
  B3_sub1     Dunn et al. subsampling once
  B3_subR     Dunn et al. repeated subsampling
  B4_gwcp     group-weighted conformal over descriptor bins
  P_w         ProtCOVER (i)+(ii): family-level weighted conformal, cross-fitted ratios
  P_gate      ProtCOVER (i)+(iii): B3_pool sets with the ESS gate
  P_full      ProtCOVER (i)+(ii)+(iii)
  B5_support  P_w sets, abstaining on the lowest max-identity families at P_full's rate
  B5_random   P_w sets, abstaining on random families at P_full's rate
  C_supp      family-level conditional calibration, class = intercept + support descriptors
  C_ratio     family-level conditional calibration, class = {1, cross-fitted density ratio}
Every method has a marginal (cc=False) and a class-conditional (cc=True) version.

Review comparisons (review_methods, class-conditional only)
  C_ratio[sub1]   C_ratio's class on one random calibration variant per family and class
  C_ratio[+desc]  class = {1, ratio, support descriptors}
  C_supp[quad]    class = intercept + support descriptors and their squares
  P_w[fitNN], C_ratio[fitNN]   NN% of calibration families fit the ratio instead of a third
"""
import numpy as np
import pandas as pd

from .conditional import THRESHOLD_TOL, FamilyQuantileLP
from .conformal import conformal_sets, gwcp_sets, subsample_sets
from .density_ratio import cross_fit_weights
from .descriptors import SCORE_STATS
from .gate import gate, kernel_ess, median_bandwidth, test_mass
from .metrics import _fam_mean, risk_coverage

RISK_GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)

DESCRIPTOR_SETS = {
    "seq": ["max_id_to_train"],
    "depth": ["log_neff", "log_neff_L"],
    "emb": ["emb_dist_to_train"],
    "support": ["max_id_to_train", "log_neff", "log_neff_L", "emb_dist_to_train"],
    "main": ["max_id_to_train", "log_neff", "log_neff_L", "emb_dist_to_train", "log_length", "log_n_variants"],
}
# Ablations added after the RECOMB 2027 reviews (ismb_methods): the main set without one descriptor
# group, and the main set with the embedding distance of a second embedding model.
DESCRIPTOR_SETS.update({
    "main-seq": [c for c in DESCRIPTOR_SETS["main"] if c not in DESCRIPTOR_SETS["seq"]],
    "main-depth": [c for c in DESCRIPTOR_SETS["main"] if c not in DESCRIPTOR_SETS["depth"]],
    "main-emb": [c for c in DESCRIPTOR_SETS["main"] if c not in DESCRIPTOR_SETS["emb"]],
    "main[emb2]": [c + "_alt" if c == "emb_dist_to_train" else c for c in DESCRIPTOR_SETS["main"]],
    # The second model's embedding distance alone (added on 2026-12-24, see configs/default.yaml).
    "emb[emb2]": ["emb_dist_to_train_alt"],
})
SCORES_SET = "main+scores"
# Descriptors that need a multiple sequence alignment; alignment-free runs (ex["no_msa"]) drop them
# everywhere: density ratio, conditional features, GWCP bins and gate.
MSA_COLS = ("log_neff", "log_neff_L")


def descriptor_columns(name, pred=None):
    if name == SCORES_SET:
        return DESCRIPTOR_SETS["main"] + [f"{pred}_{s}" for s in SCORE_STATS]
    return DESCRIPTOR_SETS[name]


class Split:
    """Calibration families split into a ratio-fitting part and a conformal part;
    test families split into cross-fitting folds. Everything here is label-free."""

    def __init__(self, desc, train, cal, test, ex, rng):
        self.desc = desc
        self.train, self.cal, self.test = np.sort(train), np.sort(cal), np.sort(test)
        perm = rng.permutation(self.cal)
        n_fit = int(round(ex["frac_cal_fit"] * len(self.cal)))
        self.cal_fit, self.cal_conf = np.sort(perm[:n_fit]), np.sort(perm[n_fit:])
        self.n_folds = ex["n_folds"]
        self.fold = rng.permutation(np.arange(len(self.test)) % self.n_folds)
        self._weights = {}
        self.drop = tuple(ex.get("drop_descriptors", ()))  # descriptors withheld from the density ratio
        self.tie = pd.Series(rng.random(len(self.test)), index=self.test)  # random tie-breaks and B5_random
        self.alt = {}  # review runs: splits of the same families with another share fitting the ratio

        # Gate statistics on standardized support descriptors (scaled over cal and test families).
        cols = [c for c in DESCRIPTOR_SETS[ex["gate_descriptors"]] if not (ex.get("no_msa") and c in MSA_COLS)]
        x = desc.loc[np.r_[self.cal, self.test], cols]
        x = (x - x.mean()) / x.std(ddof=0)
        h = median_bandwidth(x.to_numpy())
        xt = x.loc[self.test].to_numpy()
        # Kernel ESS at several bandwidths (fractions of the median distance); the
        # fraction is a gate hyperparameter chosen on the inner split.
        self.ess_conf = {sc: pd.Series(kernel_ess(x.loc[self.cal_conf].to_numpy(), xt, sc * h), index=self.test)
                         for sc in ex["gate_scale_grid"]}
        self.ess_full = {sc: pd.Series(kernel_ess(x.loc[self.cal].to_numpy(), xt, sc * h), index=self.test)
                         for sc in ex["gate_scale_grid"]}
        self.max_id = desc.loc[self.test, "max_id_to_train"]

        # GWCP bins: max identity (0, low, high) x log Neff tercile (embedding-distance tercile without alignments).
        both = desc.loc[np.r_[self.cal, self.test]]
        pos = both["max_id_to_train"][both["max_id_to_train"] > 0]
        id_bin = np.where(both["max_id_to_train"] <= 0, 0, np.where(both["max_id_to_train"] <= pos.median(), 1, 2))
        neff_bin = pd.qcut(both["emb_dist_to_train" if ex.get("no_msa") else "log_neff"], 3, labels=False).to_numpy()
        self.bin = pd.Series(3 * id_bin + neff_bin, index=both.index)
        self.q = np.bincount(self.bin.loc[self.test], minlength=9) / len(self.test)

    def weights(self, dset, clip, pred=None, seed=0, estimator="logistic"):
        """Cached cross-fitted weights: (w_cal (n_folds x n_conf), w_test (n_test,))."""
        key = (dset, clip, pred if dset == SCORES_SET else None, estimator)
        if key not in self._weights:
            cols = [c for c in descriptor_columns(dset, pred) if c not in self.drop]
            x = self.desc[cols]
            self._weights[key] = cross_fit_weights(x.loc[self.cal_fit].to_numpy(), x.loc[self.cal_conf].to_numpy(),
                                                   x.loc[self.test].to_numpy(), self.fold, clip, seed, estimator)
        return self._weights[key]

    def test_mass(self, w_cal, w_test):
        return pd.Series(test_mass(w_cal.sum(1)[self.fold], w_test), index=self.test)


def weighted_hcp(split, a, label, vfam, alpha, cc, w_cal, w_test, scheme="family", unit=None):
    """ProtCOVER (ii): family-level weighted conformal sets for all test variants.

    scheme="variant" keeps the weights but drops family-level calibration
    (every calibration variant carries its family's weight); an ablation.
    unit: optional calibration unit of each variant in place of its family (the protein-level
    baseline passes protein codes): each unit then has total base weight one, while the split,
    the density ratio and its weights stay those of the variant's family.
    """
    ci, ti = np.isin(vfam, split.cal_conf), np.isin(vfam, split.test)
    cal_code = np.searchsorted(split.cal_conf, vfam[ci])
    test_code = np.searchsorted(split.test, vfam[ti])
    a_test = a[ti]
    out = np.zeros(a_test.shape, bool)
    a_cal = a[ci, label[ci]]
    group = (vfam if unit is None else unit)[ci]
    for j in range(split.n_folds):
        sel = split.fold[test_code] == j
        out[sel] = conformal_sets(a_cal, label[ci], group, a_test[sel], alpha, scheme, cc,
                                  w_cal=w_cal[j][cal_code], w_test=w_test[test_code[sel]])
    return out


def gwcp_ratio_bins(split, a, label, vfam, alpha, w_cal, w_test, n_bins=9):
    """GWCP with ProtCOVER's information (a review comparison): for the queries of test fold j, the
    remaining calibration families and the fold's test families are binned at the ninths of the
    fold-j ratio, the targets are the bin frequencies over the fold's test families, and GWCP
    calibrates on the remaining calibration families, class-conditionally."""
    ci, te = np.isin(vfam, split.cal_conf), np.isin(vfam, split.test)
    a_c, y_c, f_c = a[ci, label[ci]], label[ci], vfam[ci]
    cal_code = np.searchsorted(split.cal_conf, f_c)
    test_code = np.searchsorted(split.test, vfam[te])
    a_test = a[te]
    out = np.zeros(a_test.shape, bool)
    for j in range(split.n_folds):
        idx = np.flatnonzero(split.fold == j)
        edges = np.quantile(np.r_[w_cal[j], w_test[idx]], np.arange(1, n_bins) / n_bins)
        bin_c = np.searchsorted(edges, w_cal[j], side="right")
        q = np.bincount(np.searchsorted(edges, w_test[idx], side="right"), minlength=n_bins) / len(idx)
        rows = split.fold[test_code] == j
        out[rows] = gwcp_sets(a_c, y_c, f_c, bin_c[cal_code], a_test[rows], alpha, q, True)
    return out


def one_per_family(vfam, label, rng):
    """For subsampling baselines: a random variant of each family, and of each (family, class),
    as masks over all variants, keyed None (any class), 0 and 1."""
    out = {}
    for y in (None, 0, 1):
        idx = np.arange(len(vfam)) if y is None else np.flatnonzero(label == y)
        perm = rng.permutation(idx)
        _, first = np.unique(vfam[perm], return_index=True)
        m = np.zeros(len(vfam), bool)
        m[perm[first]] = True
        out[y] = m
    return out


def conditional_programs(split, a, label, vfam, cc, cols=None, w_cal=None, w_test=None, quad=False, sub=None,
                         feat=None, unit=None):
    """The programs of family_conditional (see there for the arguments). Yields, per program,
    (test-family indices, their features, class y or None, calibration scores, their families
    (their units, if `unit` is given), their features)."""
    z = lambda fams: np.empty((len(fams), 0))
    if feat is not None:
        z = lambda fams: feat.loc[fams].to_numpy(float)
    elif cols is not None:
        x = split.desc[cols]
        mu, sd = x.loc[split.cal].mean(), x.loc[split.cal].std(ddof=0).replace(0.0, 1.0)

        def z(fams):
            v = ((x.loc[fams] - mu) / sd).to_numpy()
            return np.column_stack([v, v ** 2]) if quad else v
    jobs = []  # (calibration families, their features, test-family indices, their features)
    if w_cal is None:
        one = lambda fams: np.ones((len(fams), 1))
        jobs.append((split.cal, np.column_stack([one(split.cal), z(split.cal)]), np.arange(len(split.test)),
                     np.column_stack([one(split.test), z(split.test)])))
    else:
        zc, zt = z(split.cal_conf), z(split.test)
        for j in range(split.n_folds):
            idx = np.flatnonzero(split.fold == j)
            jobs.append((split.cal_conf, np.column_stack([np.ones(len(split.cal_conf)), w_cal[j], zc]),
                         idx, np.column_stack([np.ones(len(idx)), w_test[idx], zt[idx]])))
    for cal_fams, phi_fam, test_idx, phi_test in jobs:
        ci = np.isin(vfam, cal_fams)
        f_cal, y_cal = vfam[ci], label[ci]
        a_cal = a[ci, y_cal]
        phi_cal = phi_fam[np.searchsorted(cal_fams, f_cal)]
        g_cal = f_cal if unit is None else unit[ci]
        for y in ([None] if not cc else [0, 1]):
            k = np.ones(len(a_cal), bool) if y is None else (y_cal == y)
            if sub is not None:
                k &= sub[y][ci]
            yield test_idx, phi_test, y, a_cal[k], g_cal[k], phi_cal[k]


def family_conditional(split, a, label, vfam, alpha, cc, cols=None, w_cal=None, w_test=None, quad=False, sub=None,
                       feat=None, unit=None):
    """Family-level conditional calibration sets for all test variants (protcover/conditional.py).

    With `cols` alone, the feature class is an intercept plus those descriptors (standardized on the
    calibration families, which leaves the class unchanged; `quad` adds their squares) and every
    calibration family is used; `feat` (a DataFrame indexed by family) gives the features directly,
    unstandardized. With cross-fitted ratios (w_cal, w_test), the class is {1, w_hat}, plus
    the standardized `cols` if given: for queries in fold j, the calibration families are
    split.cal_conf with the fold-j ratio as feature. `sub` (from one_per_family) keeps one calibration
    score per family, which is conditional calibration of Gibbs et al. applied to one variant per family.
    `unit` (one code per variant, nested in families) replaces the family as the calibration unit:
    each unit has total weight one and carries its family's features (the protein-level baseline).
    Returns (sets, abstain): abstain marks variants of families whose program is unbounded for every
    label, so their set is {0, 1} by construction.
    """
    te = np.isin(vfam, split.test)
    test_code = np.searchsorted(split.test, vfam[te])
    thr = np.full((len(split.test), 2), np.nan)
    for test_idx, phi_test, y, a_k, f_k, phi_k in conditional_programs(split, a, label, vfam, cc, cols, w_cal, w_test,
                                                                       quad, sub, feat, unit):
        lp = FamilyQuantileLP(a_k, f_k, phi_k, alpha)
        q = np.array([lp.threshold(phi_test[i]) for i in range(len(test_idx))])
        for yy in ((0, 1) if y is None else (y,)):
            thr[test_idx, yy] = q
    sets = a[te] <= thr[test_code] + THRESHOLD_TOL
    return sets, np.isinf(thr).all(axis=1)[test_code]


def _abstain(sets, fam_abstain, test_code):
    ab = np.asarray(fam_abstain)[test_code]
    s = sets.copy()
    s[ab] = True
    return s, ab


def review_methods(split, a, label, vfam, alpha, ex, rng):
    """Comparisons added after the second external review (class-conditional only): conditional
    calibration on one random variant per family (Gibbs et al. applied per family), richer feature
    classes, and other shares of calibration families for fitting the ratio. At alpha 0.1, plus the
    one-variant baseline at every alpha for the matched-coverage comparison."""
    out, at10 = [], np.isclose(alpha, 0.1)
    w_cal, w_test = split.weights("main", ex["clip"])
    cols = ex["conditional"]["primary"]
    if at10:
        out.append(("C_ratio", True, *family_conditional(split, a, label, vfam, alpha, True, w_cal=w_cal, w_test=w_test)))
    out.append(("C_ratio[sub1]", True, *family_conditional(split, a, label, vfam, alpha, True, w_cal=w_cal, w_test=w_test,
                                                           sub=one_per_family(vfam, label, rng))))
    if at10:
        out.append(("C_ratio[+desc]", True, *family_conditional(split, a, label, vfam, alpha, True, cols=cols,
                                                                w_cal=w_cal, w_test=w_test)))
        out.append(("C_supp[quad]", True, *family_conditional(split, a, label, vfam, alpha, True, cols=cols, quad=True)))
        # Method against information: GWCP with ProtCOVER's ratio as its bins, and conditional calibration
        # with GWCP's information (the class of functions constant on GWCP's bins).
        out.append(("B4_gwcp[w]", True, gwcp_ratio_bins(split, a, label, vfam, alpha, w_cal, w_test), None))
        onehot = pd.get_dummies(split.bin).reindex(columns=range(9), fill_value=False).iloc[:, 1:].astype(float)
        out.append(("C_bins", True, *family_conditional(split, a, label, vfam, alpha, True, feat=onehot)))
        for f, alt in split.alt.items():
            wc, wt = alt.weights("main", ex["clip"])
            out.append((f"P_w[fit{100 * f:.0f}]", True, weighted_hcp(alt, a, label, vfam, alpha, True, wc, wt), None))
            out.append((f"C_ratio[fit{100 * f:.0f}]", True, *family_conditional(alt, a, label, vfam, alpha, True,
                                                                                w_cal=wc, w_test=wt)))
    return out


ISMB_GROUPS = ("protein", "descriptors", "clip", "estimators", "embedding")


def ismb_methods(split, a, label, vfam, vprot, alpha, ex, pred):
    """Comparisons added after the RECOMB 2027 reviews (class-conditional, alpha 0.1 only), in the
    groups of ex["ismb_only"]; declared in configs/default.yaml (experiment.ismb) before their first run.

      protein      the protein, not the family, as the calibration unit of HCP, ProtCOVER-W and
                   ProtCOVER (same family-disjoint splits, ratios and family-weighted metrics)
      descriptors  ProtCOVER (C_ratio) with the ratio fitted on one descriptor group, on the main set
                   without one group, and with predictor score summaries; ProtCOVER-D (C_supp)
                   conditioned on one group and on all but one
      clip         ProtCOVER with other clipping levels of the ratio
      estimators   ProtCOVER and ProtCOVER-W with other density-ratio estimators
      embedding    ProtCOVER and ProtCOVER-D with the embedding distance of a second embedding model,
                   and ProtCOVER with the embedding distance alone, for each of the two models
    Unchanged reference rows (B3_pool, P_w, C_ratio, C_supp) are included so every run can be read
    on its own and checked against the main run."""
    if not np.isclose(alpha, 0.1):
        return []
    groups, out, done = ex["ismb_only"], [], set()
    clip, cond = ex["clip"], ex["conditional"]["primary"]
    w_cal, w_test = split.weights("main", clip)

    def add(name, sets, abstain=None):
        if name not in done:
            done.add(name)
            out.append((name, True, sets, abstain))

    def ratio(name, dset=None, clip_=clip, estimator="logistic", unit=None, weighting=False):
        wc, wt = split.weights(dset or "main", clip_, pred, estimator=estimator)
        if weighting:
            add(f"P_w[{name}]", weighted_hcp(split, a, label, vfam, alpha, True, wc, wt, unit=unit))
        add(f"C_ratio[{name}]", *family_conditional(split, a, label, vfam, alpha, True, w_cal=wc, w_test=wt, unit=unit))

    def reference(supp=False):
        add("C_ratio", *family_conditional(split, a, label, vfam, alpha, True, w_cal=w_cal, w_test=w_test))
        if supp:
            add("C_supp", *family_conditional(split, a, label, vfam, alpha, True, cols=cond))

    if "protein" in groups:
        cal, te = np.isin(vfam, split.cal), np.isin(vfam, split.test)
        a_c, y_c = a[cal, label[cal]], label[cal]
        add("B3_pool", conformal_sets(a_c, y_c, vfam[cal], a[te], alpha, "family", True))
        add("B3_pool[protein]", conformal_sets(a_c, y_c, vprot[cal], a[te], alpha, "family", True))
        add("P_w", weighted_hcp(split, a, label, vfam, alpha, True, w_cal, w_test))
        reference()
        ratio("protein", unit=vprot, weighting=True)
    if "descriptors" in groups:
        reference(supp=True)
        for dset in ["seq", "depth", "emb", "support", "main-seq", "main-depth", "main-emb", SCORES_SET]:
            ratio(dset, dset)
        for g in ["seq", "depth", "emb"]:
            add(f"C_supp[{g}]", *family_conditional(split, a, label, vfam, alpha, True,
                                                    cols=[c for c in cond if c in DESCRIPTOR_SETS[g]]))
            add(f"C_supp[-{g}]", *family_conditional(split, a, label, vfam, alpha, True,
                                                     cols=[c for c in cond if c not in DESCRIPTOR_SETS[g]]))
    if "clip" in groups:
        reference()
        for c in ex["clip_ablation"]:
            ratio("noclip" if c is None else f"clip{c:g}", clip_=c)
    if "estimators" in groups:
        add("P_w", weighted_hcp(split, a, label, vfam, alpha, True, w_cal, w_test))
        reference()
        for est in ex["ismb"]["estimators"]:
            ratio(est, estimator=est, weighting=True)
    if "embedding" in groups:
        if "emb_dist_to_train_alt" not in split.desc:
            raise ValueError("the embedding group needs the file named by experiment.ismb.alt_embeddings")
        reference(supp=True)
        ratio("emb2", "main[emb2]")
        # Embedding distance alone, first and second model: the only cells where the two models can differ
        # visibly, because the full descriptor set does as well without any embedding distance.
        ratio("emb", "emb")
        ratio("emb2only", "emb[emb2]")
        add("C_supp[emb2]", *family_conditional(split, a, label, vfam, alpha, True,
                                                cols=[c + "_alt" if c == "emb_dist_to_train" else c for c in cond]))
    return out


def run_methods(split, a, label, vfam, alpha, ex, gate_params, pred, rng, ablations=True, vprot=None):
    """Returns a list of (method, cc, sets, abstain-per-test-variant or None)."""
    if ex.get("review_only"):
        return review_methods(split, a, label, vfam, alpha, ex, rng)
    if ex.get("ismb_only"):
        return ismb_methods(split, a, label, vfam, vprot, alpha, ex, pred)
    cal, te = np.isin(vfam, split.cal), np.isin(vfam, split.test)
    tf = np.searchsorted(split.test, vfam[te])
    a_c, y_c, f_c = a[cal, label[cal]], label[cal], vfam[cal]
    out = []
    w_cal, w_test = split.weights("main", ex["clip"])
    pi = split.test_mass(w_cal, w_test)
    for cc in (False, True):
        out.append(("B1_split", cc, conformal_sets(a_c, y_c, f_c, a[te], alpha, "variant", cc), None))
        hcp = conformal_sets(a_c, y_c, f_c, a[te], alpha, "family", cc)
        out.append(("B3_pool", cc, hcp, None))
        out.append(("B3_sub1", cc, subsample_sets(a_c, y_c, f_c, a[te], alpha, 1, rng, cc), None))
        out.append(("B3_subR", cc, subsample_sets(a_c, y_c, f_c, a[te], alpha, ex["n_subsample"], rng, cc), None))
        out.append(("B4_gwcp", cc, gwcp_sets(a_c, y_c, f_c, split.bin.loc[f_c].to_numpy(), a[te], alpha, split.q, cc), None))

        pw = weighted_hcp(split, a, label, vfam, alpha, cc, w_cal, w_test)
        out.append(("P_w", cc, pw, None))
        m, _, sc = gate_params[("P_gate", cc)]
        out.append(("P_gate", cc, *_abstain(hcp, (split.ess_full[sc] < m).to_numpy(), tf)))
        m, tau, sc = gate_params[("P_full", cc)]
        fam_ab = gate(split.ess_conf[sc], pi, m, tau)
        out.append(("P_full", cc, *_abstain(pw, fam_ab, tf)))

        n_abs = int(fam_ab.sum())
        order = pd.DataFrame({"s": split.max_id, "t": split.tie}).sort_values(["s", "t"]).index
        sup = pd.Series(False, index=split.test)
        sup.loc[order[:n_abs]] = True
        out.append(("B5_support", cc, *_abstain(pw, sup.to_numpy(), tf)))
        rnd = pd.Series(False, index=split.test)
        rnd.loc[split.tie.sort_values().index[:n_abs]] = True
        out.append(("B5_random", cc, *_abstain(pw, rnd.to_numpy(), tf)))

        cond = ex.get("conditional")
        if cond and not ex.get("skip_conditional"):
            if np.isclose(alpha, 0.1) or cond.get("all_alphas"):
                out.append(("C_supp", cc, *family_conditional(split, a, label, vfam, alpha, cc, cols=cond["primary"])))
            if cond.get("ratio_variant") and (np.isclose(alpha, 0.1) or cond.get("all_alphas")):
                out.append(("C_ratio", cc, *family_conditional(split, a, label, vfam, alpha, cc, w_cal=w_cal, w_test=w_test)))

        if ablations:
            out.append(("P_w[variant]", cc,
                        weighted_hcp(split, a, label, vfam, alpha, cc, w_cal, w_test, scheme="variant"), None))
            for dset in ["seq", "depth", "emb", "support", SCORES_SET]:
                wc, wt = split.weights(dset, ex["clip"], pred)
                out.append((f"P_w[{dset}]", cc, weighted_hcp(split, a, label, vfam, alpha, cc, wc, wt), None))
            for clip in ex["clip_ablation"]:
                wc, wt = split.weights("main", clip)
                name = "P_w[noclip]" if clip is None else f"P_w[clip{clip:g}]"
                out.append((name, cc, weighted_hcp(split, a, label, vfam, alpha, cc, wc, wt), None))
    return out


def risk_scores(split, ex, scale):
    """Per-family abstention scores (higher = more support, retained first).
    Random abstention is averaged over many orders in run_experiments.py."""
    w_cal, w_test = split.weights("main", ex["clip"])
    return {"ess": split.ess_conf[scale], "mass": -split.test_mass(w_cal, w_test),
            "support": split.max_id + 1e-9 * split.tie}


def _retained_cov(sets, label, code, n_fam, abstain, cc):
    keep = ~abstain
    cov = sets[np.arange(len(label)), label]
    if not cc:
        return np.nanmean(_fam_mean(cov, code, n_fam, keep))
    vals = [np.nanmean(_fam_mean(cov, code, n_fam, keep & (label == c))) if (keep & (label == c)).any() else np.nan
            for c in (0, 1)]
    return np.nanmin(vals)


def tune_gate(split, a, label, vfam, alpha, ex):
    """Choose the gate hyperparameters (m, tau, kernel scale) on an inner split of train families.

    The kernel scale minimizes the inner risk-coverage AURC of the ESS ranking
    on the ungated sets. Among (m, tau) settings whose inner abstention rate is
    within the pre-declared budget ex["gate_budget"], the retained
    family-weighted coverage (class-conditional versions: the minimum over the
    two classes) is computed; the least-abstaining setting within
    ex["gate_cov_tol"] of the best retained coverage is chosen.
    """
    cal, te = np.isin(vfam, split.cal), np.isin(vfam, split.test)
    tf, yt = np.searchsorted(split.test, vfam[te]), label[te]
    n_fam = len(split.test)
    a_c, y_c, f_c = a[cal, label[cal]], label[cal], vfam[cal]
    w_cal, w_test = split.weights("main", ex["clip"])
    pi = split.test_mass(w_cal, w_test)
    params, rows = {}, []
    for cc in (False, True):
        hcp = conformal_sets(a_c, y_c, f_c, a[te], alpha, "family", cc)
        pw = weighted_hcp(split, a, label, vfam, alpha, cc, w_cal, w_test)
        for method, sets, ess_by, taus in (("P_gate", hcp, split.ess_full, [np.inf]), ("P_full", pw, split.ess_conf, ex["gate_tau_grid"])):
            aurc = {sc: risk_coverage(sets, yt, vfam[te], ess_by[sc].set_axis(split.test), RISK_GRID)[1] for sc in ess_by}
            sc = min(aurc, key=lambda k: (aurc[k], k))
            ess = ess_by[sc]
            cands = []
            for m in ex["gate_m_grid"]:
                for tau in taus:
                    fam_ab = gate(ess, pi, m, tau)
                    ab = fam_ab[tf]
                    rate = fam_ab.mean()
                    cov = _retained_cov(sets, yt, tf, n_fam, ab, cc) if rate < 1 else np.nan
                    cands.append((m, tau, rate, cov))
                    rows.append({"method": method, "cc": cc, "scale": sc, "aurc": aurc[sc], "m": m, "tau": tau,
                                 "abstain_rate": rate, "ret_cov": cov})
            within = [c for c in cands if c[2] <= ex["gate_budget"] and not np.isnan(c[3])]
            top = max(c[3] for c in within)
            ok = [c for c in within if c[3] >= top - ex["gate_cov_tol"]]
            best = min(ok, key=lambda c: (c[2], c[0], -c[1]))
            params[(method, cc)] = (best[0], best[1], sc)
    return params, pd.DataFrame(rows)
