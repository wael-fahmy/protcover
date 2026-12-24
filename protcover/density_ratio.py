"""Family-level density ratios w(d) = dP_target / dP_cal from label-free descriptors.

A logistic classifier separates calibration families (class 0) from target
families (class 1); its odds, corrected for the class sizes, estimate the
density ratio. Regularization is chosen by internal cross-validation on the
log loss of this membership task (no variant labels are used).

Cross-fitting keeps the weights independent of the families they are applied
to: calibration families are split into a fitting part and a conformal part,
and target families into folds. The ratio applied to target fold j and to the
conformal calibration families is fitted on the fitting calibration families
against the target families outside fold j.
"""
import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _neg_log_loss(est, x, y):
    """Mean log likelihood (same ordering as sklearn's neg_log_loss, without its input validation)."""
    p = np.clip(est.predict_proba(x)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


ESTIMATORS = ("logistic", "gbm", "ulsif")
# Fixed settings of the alternative estimators (declared in configs/default.yaml, experiment.ismb,
# before their first run; they are ablations and are never tuned on coverage).
GBM_PARAMS = dict(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0,
                  early_stopping=False)
ULSIF_SIGMAS = (0.5, 1.0, 2.0, 4.0)  # kernel width, as a multiple of the median pairwise distance
ULSIF_LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0)
ULSIF_CENTERS = 100


def _sqdist(x, c):
    return np.maximum((x ** 2).sum(1)[:, None] - 2.0 * x @ c.T + (c ** 2).sum(1)[None, :], 0.0)


def _ulsif_alpha(k_src, k_tgt, lam):
    h_mat = k_src.T @ k_src / len(k_src)
    alpha = np.linalg.solve(h_mat + lam * np.eye(h_mat.shape[0]), k_tgt.mean(0))
    return np.maximum(alpha, 0.0)


def _fit_ulsif(x_src, x_tgt, seed):
    """Unconstrained least-squares importance fitting (Kanamori, Hido and Sugiyama, 2009): the ratio
    is a nonnegative combination of Gaussian kernels centred on target points, fitted by ridge
    regression in closed form. The kernel width and the penalty minimize the held-out value of the
    least-squares objective, 0.5 * mean_src r^2 - mean_tgt r, over five folds. Label-free."""
    rng = np.random.default_rng([seed, 7])
    mu, sd = x_src.mean(0), x_src.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    xs, xt = (x_src - mu) / sd, (x_tgt - mu) / sd
    centers = xt[rng.permutation(len(xt))[:ULSIF_CENTERS]]
    both = np.vstack([xs, xt])
    sub = both[rng.permutation(len(both))[:500]]
    d = np.sqrt(_sqdist(sub, sub))
    med = float(np.median(d[np.triu_indices(len(sub), 1)])) or 1.0
    ds, dt = _sqdist(xs, centers), _sqdist(xt, centers)
    fs, ft = rng.permutation(len(xs)) % 5, rng.permutation(len(xt)) % 5
    best = None
    for sig in ULSIF_SIGMAS:
        ks, kt = np.exp(-ds / (2.0 * (sig * med) ** 2)), np.exp(-dt / (2.0 * (sig * med) ** 2))
        for lam in ULSIF_LAMBDAS:
            score = 0.0
            for f in range(5):
                a = _ulsif_alpha(ks[fs != f], kt[ft != f], lam)
                score += 0.5 * np.mean((ks[fs == f] @ a) ** 2) - np.mean(kt[ft == f] @ a)
            if best is None or score < best[0]:
                best = (score, sig, lam)
    _, sig, lam = best
    width = 2.0 * (sig * med) ** 2
    alpha = _ulsif_alpha(np.exp(-ds / width), np.exp(-dt / width), lam)

    def log_ratio(z):
        r = np.exp(-_sqdist((np.asarray(z, float) - mu) / sd, centers) / width) @ alpha
        return np.log(np.maximum(r, 1e-300))
    return log_ratio


def fit_ratio(x_src, x_tgt, seed=0, estimator="logistic"):
    """Log density ratio log dP_tgt/dP_src as a function of the descriptors.

    estimator: "logistic" (default: L2 logistic membership classifier, penalty by internal
    cross-validation), "gbm" (gradient-boosted trees as the membership classifier, fixed settings)
    or "ulsif" (direct least-squares ratio fitting with Gaussian kernels)."""
    if estimator == "ulsif":
        return _fit_ulsif(np.asarray(x_src, float), np.asarray(x_tgt, float), seed)
    x = np.vstack([x_src, x_tgt])
    y = np.r_[np.zeros(len(x_src)), np.ones(len(x_tgt))]
    log_prior = np.log(len(x_src) / len(x_tgt))
    if estimator == "logistic":
        clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=5, scoring=_neg_log_loss, max_iter=2000,
                                                                   random_state=seed))
    elif estimator == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(random_state=seed, **GBM_PARAMS)
    else:
        raise ValueError(estimator)
    clf.fit(x, y)
    return lambda z: log_prior + clf.decision_function(z)  # log density ratio


def cross_fit_weights(x_cal_fit, x_cal_conf, x_test, fold, clip, seed=0, estimator="logistic"):
    """Returns (cal weights per fold (n_folds x n_conf), test weights).

    fold: fold index of each test family. Within each fold, weights are
    rescaled to mean 1 over the fitting calibration families and then
    clipped to [1 / clip, clip] (clip=None: no clipping). The scale and the
    clipping level therefore depend only on the fitting data, so the weight
    applied to a family is a fixed function of its descriptor.
    """
    n_folds = int(fold.max()) + 1
    w_cal = np.zeros((n_folds, len(x_cal_conf)))
    w_test = np.zeros(len(x_test))
    for j in range(n_folds):
        log_ratio = fit_ratio(x_cal_fit, x_test[fold != j], seed=seed + j, estimator=estimator)
        lc, lt = log_ratio(x_cal_conf), log_ratio(x_test[fold == j])
        # Normalize in log space (mean 1 over the fitting calibration
        # families) so near-separable descriptors cannot overflow.
        lf = log_ratio(x_cal_fit)
        log_scale = logsumexp(lf) - np.log(len(lf))
        wc = np.exp(np.clip(lc - log_scale, -700, 700))
        wt = np.exp(np.clip(lt - log_scale, -700, 700))
        if clip is not None:
            wc, wt = np.clip(wc, 1.0 / clip, clip), np.clip(wt, 1.0 / clip, clip)
        w_cal[j], w_test[fold == j] = wc, wt
    return w_cal, w_test


def ess(w):
    """Effective sample size (sum w)^2 / sum w^2 along the last axis; 0 when all weights are 0."""
    w = np.asarray(w, float)
    s2 = (w ** 2).sum(-1)
    return np.divide(w.sum(-1) ** 2, s2, out=np.zeros(np.shape(s2)), where=s2 > 0)
