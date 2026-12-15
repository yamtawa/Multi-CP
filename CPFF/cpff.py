"""
CPFF: combining conformal prediction methods through a multi-dimensional nonconformity score.

Each method contributes an axis a_j(x, y), evaluated at every candidate y (a bin of the regression target or a class),
so an axis stack has shape (d, n_samples, n_candidates). Everything below is fit on D_build only:
  1. the Fisher-SNR projection keeps an orthonormal basis of the leading generalized eigenvectors of the pencil
     (M, S_w), where M is the second moment of the true-minus-rest contrasts and S_w the pooled within-class scatter;
     the number of retained directions d' is the number of generalized eigenvalues above a threshold tau;
  2. the projected space is segmented into cells centered at the true-label points of D_build, and each cell is scored by
     D_i = 1 + F_i / T_i, its ratio of false-label to true-label points;
  3. the fused score of a candidate is the mean D of its K nearest cells; read along the candidates of a sample it is a
     one-dimensional score that is calibrated on D_re-cal with ordinary split conformal prediction.
The defaults are the paper's FLAGSHIP configuration: tau = 1.5 and K = 2. The variant without denoising is no projection
and K = 1 (the nearest cell).
"""
import numpy as np
from scipy.linalg import eigh
from scipy.spatial import KDTree
from scipy.special import log_softmax, softmax


# ---------------------------------------------------------------------------------------------- candidates and labels
def normalize(p):
    """Clip a density (..., n_candidates) at zero and renormalize it to sum to one."""
    p = np.clip(np.asarray(p, np.float64), 0.0, None)
    return p / (p.sum(-1, keepdims=True) + 1e-12)


def bin_index(y, bins):
    """Index of the bin center closest to each continuous label."""
    return np.abs(bins[None, :] - y[:, None]).argmin(1)


def true_rest(S, labels):
    """Split an axis stack S (d, n, C) into the true-label points (d, n) and the other candidates (d, n, C - 1)."""
    d, n, C = S.shape
    is_true = np.zeros((n, C), dtype=bool)
    is_true[np.arange(n), labels] = True
    return S[:, is_true], S[:, ~is_true].reshape(d, n, C - 1)


# --------------------------------------------------------------------------------- classification scores (one axis each)
def aps_scores(p, rng):
    """Randomized APS (Romano et al., 2020)."""
    order = p.argsort(1)[:, ::-1]
    srt = np.take_along_axis(p, order, axis=1)
    scores = srt.cumsum(axis=1) - rng.random((len(p), 1)) * srt
    return np.take_along_axis(scores, order.argsort(axis=1), axis=1)


def raps_scores(p, rng, k_reg=5, lam=0.05):
    """RAPS (Angelopoulos et al., 2021): APS with a penalty lam on every rank beyond k_reg."""
    reg = np.array(k_reg * [0] + (p.shape[1] - k_reg) * [lam])[None, :]
    order = p.argsort(1)[:, ::-1]
    srt = np.take_along_axis(p, order, axis=1) + reg
    scores = srt.cumsum(axis=1) - rng.random((len(p), 1)) * srt
    return np.take_along_axis(scores, order.argsort(axis=1), axis=1)


def saps_scores(p, rng, lam=0.3):
    """SAPS (Huang et al., 2024): the largest probability, plus a penalty lam per rank for the other classes."""
    n, C = p.shape
    order = p.argsort(1)[:, ::-1]
    srt = np.take_along_axis(p, order, axis=1)
    scores = (np.arange(C) - 1 + rng.random((n, 1))) * lam
    scores[:, 0] = srt[:, 0] * rng.random(n)
    scores[:, 1:] += srt[:, :1]
    return np.take_along_axis(scores, order.argsort(axis=1), axis=1)


def rank_scores(p):
    """RANK (Luo and Zhou, 2024): the rank of the class, with one minus its probability as a tie-break."""
    ranks = np.empty(p.shape, dtype=np.int64)
    np.put_along_axis(ranks, p.argsort(1)[:, ::-1], np.arange(p.shape[1])[None, :].repeat(len(p), 0), axis=1)
    return ranks + (1.0 - p)


def entropy_reweight(p, temperature):
    """Entropy-reweighted softmax(log p / (H(p) * temperature)) used by ER-APS (Luo and Zhou, 2024)."""
    p = np.clip(np.asarray(p, np.float64), 1e-12, None)
    z = np.log(p) / np.maximum(-(p * np.log(p)).sum(1, keepdims=True) * temperature, 1e-6)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def temperature_scale(p, temperature):
    """Temperature reshape p^(1 / T), renormalized, used by TS-RAPS."""
    z = np.clip(p, 1e-12, None) ** (1.0 / temperature)
    return z / (z.sum(-1, keepdims=True) + 1e-12)


def fit_temperature(scores, p_fit, y_fit, p_val, y_val, alpha, seed, grid=(0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0),
                    quantile=None):
    """Temperature of a tuned score (ER-APS, TS-RAPS), fit on a split of D_build: `scores(p, t, rng)` gives the scores at
    temperature t; the chosen t has the smallest validation set size among those whose validation coverage is within
    0.02 of the target. The same random draw is used for every temperature; `quantile` (scores, alpha) -> threshold
    defaults to `conformal_quantile`."""
    quantile = quantile or conformal_quantile
    candidates = []
    for t in grid:
        rng = np.random.RandomState(seed)
        s_fit, s_val = scores(p_fit, t, rng), scores(p_val, t, rng)
        sets = s_val <= quantile(s_fit[np.arange(len(y_fit)), y_fit], alpha)
        coverage = sets[np.arange(len(y_val)), y_val].mean()
        candidates.append((coverage >= 1 - alpha - 0.02, sets.sum(1).mean(), t))
    return min([c for c in candidates if c[0]] or candidates, key=lambda c: c[1])[2]


def eraps_scores(p, temperature, rng):
    """ER-APS: APS on the entropy-reweighted softmax (`entropy_reweight`)."""
    return aps_scores(entropy_reweight(p, temperature), rng)


def tsraps_scores(p, temperature, rng):
    """TS-RAPS: RAPS on the temperature-scaled softmax."""
    return raps_scores(temperature_scale(p, temperature), rng)


# --------------------------------------------------------------------------------------- feature-based axes (D_build fit)
class KNNDensity:
    """Local label density: every one of the k nearest D_build samples in the standardized feature space votes for the
    candidates around its label with a triangular kernel of half-width `bandwidth`."""

    def __init__(self, features, labels, n_candidates, k=12, bandwidth=2.0):
        self.mean, self.std = features.mean(0), features.std(0) + 1e-8
        self.tree = KDTree((features - self.mean) / self.std)
        self.labels, self.k = labels, k
        c = np.arange(n_candidates)
        self.kernel = np.maximum(0.0, 1.0 - np.abs(c[None, :] - c[:, None]) / bandwidth)

    def __call__(self, features, exclude_self=False):
        """Density of shape (n, n_candidates); exclude_self drops the nearest neighbor (the query itself on D_build)."""
        k = min(len(self.labels), self.k + exclude_self)
        neighbors = self.tree.query((features - self.mean) / self.std, k=k)[1].reshape(len(features), -1)
        if exclude_self and k > 1:
            neighbors = neighbors[:, 1:]
        votes = self.kernel[self.labels[neighbors]].sum(1)
        total = votes.sum(1, keepdims=True)
        return np.where(total > 0, votes / (total + 1e-12), votes)


class KronLLLA:
    """Last-layer Laplace approximation (Kristiadi et al., 2020) with the defaults of Laplace Redux (Daxberger et al.,
    2021): a Kronecker-factored GGN of the softmax likelihood over the last layer [W, b], an isotropic prior precision
    chosen by the Laplace marginal likelihood on a log grid 1e-6 .. 1e6, and the probit predictive
    softmax(z / sqrt(1 + pi / 8 * var(z))) on the logits z.
    Fit on (features, logits, labels) of the fitting set with the trained head W (n_candidates, n_features) and b;
    `lam` is the fitted prior precision."""

    def __init__(self, features, logits, labels, W, b):
        A_ = np.hstack([features, np.ones((len(features), 1))])
        p = softmax(logits, 1)
        A = A_.T @ A_                                                         # input factor
        G = (np.einsum("nc,cd->cd", p, np.eye(p.shape[1])) - np.einsum("nc,nd->cd", p, p)) / len(p)   # output factor
        self.alpha, self.U = np.linalg.eigh(A)
        self.gamma, self.V = np.linalg.eigh(G)
        self.alpha, self.gamma = np.clip(self.alpha, 0, None), np.clip(self.gamma, 0, None)
        theta2, n_params = float((W ** 2).sum() + (b ** 2).sum()), W.size + b.size
        log_lik = float(log_softmax(logits, 1)[np.arange(len(labels)), labels].sum())
        eig = np.outer(self.gamma, self.alpha)                                # eigenvalues of the Kronecker GGN
        grid = np.logspace(-6, 6, 241)
        evidence = [log_lik - 0.5 * np.log(eig + lam).sum() + 0.5 * n_params * np.log(lam) - 0.5 * lam * theta2
                    for lam in grid]
        self.lam = float(grid[int(np.argmax(evidence))])
        self.inv = 1.0 / (eig + self.lam)

    def __call__(self, features, logits):
        """Probit predictive density (n, n_candidates)."""
        B = (np.hstack([features, np.ones((len(features), 1))]) @ self.U) ** 2
        var = (B @ self.inv.T) @ (self.V ** 2).T                              # variance of every logit
        return softmax(logits / np.sqrt(1 + np.pi / 8 * var), 1)


def axis_scales(S, density_axes):
    """Per-axis factors (fit on D_build) that give every axis the pooled standard deviation of the density axes."""
    std = S.reshape(len(S), -1).std(1)
    return np.where(std > 1e-9, S[density_axes].std() / std, 0.0)


def type_scales(S, kinds):
    """Per-type factors (fit on D_build): density axes (kind "") keep 1, and all axes of the same score kind share one
    factor that gives them the pooled standard deviation of the density axes."""
    kinds = np.asarray(kinds)
    density_std, scales = float(S[kinds == ""].std()), np.ones(len(S))
    for kind in {k for k in kinds if k}:
        std = float(S[kinds == kind].std())
        scales[kinds == kind] = density_std / std if std > 1e-9 else 0.0
    return scales


# ------------------------------------------------------------------------------------------------------ the fused score
def fisher_projection(S, labels, tau=1.5, n_keep=None):
    """Fisher-SNR projection of a D_build axis stack S (d, n, C) at its true labels: returns W (d', d), an orthonormal
    basis of the top-d' generalized eigenvectors of (M, S_w), and the generalized eigenvalues in decreasing order.
    M is the second moment of the true-minus-mean-rest contrasts, S_w the pooled within-class scatter of true and rest
    points, and d' = #{eigenvalues > tau} (at least one), or n_keep when given."""
    true, rest = true_rest(S, labels)
    d = len(S)
    contrast = (true - rest.mean(2)).T
    true_c = true.T - true.T.mean(0)
    rest_c = rest.reshape(d, -1).T - rest.reshape(d, -1).T.mean(0)
    within = (true_c.T @ true_c + rest_c.T @ rest_c) / (len(true_c) + len(rest_c))
    within += (1e-6 * np.trace(within) / d + 1e-12) * np.eye(d)
    signal = contrast.T @ contrast / len(contrast)
    eigenvalues, G = eigh(signal, within)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, G = eigenvalues[order], G[:, order]
    n_keep = min(max(1, int((eigenvalues > tau).sum())), d) if n_keep is None else min(int(n_keep), d)
    return np.linalg.qr(G[:, :n_keep])[0].T, eigenvalues


class CPFF:
    """The fused score: optional Fisher-SNR projection, then cells scored by D_i = 1 + F_i / T_i, both fit on D_build,
    read out as the mean D of the K = readout_k nearest cells. The defaults are the paper's FLAGSHIP denoising
    (tau = 1.5, K = 2); the variant without denoising is CPFF(project=False, readout_k=1).
    After fit, `W` is the projection (None without denoising), `eigenvalues` the Fisher-SNR spectrum, `centers` the
    cell centers (d', n_cells), `counts` the D_build true points per center and `D` the cell scores."""

    def __init__(self, project=True, tau=1.5, readout_k=2, n_keep=None):
        self.project, self.tau, self.readout_k, self.n_keep = project, tau, int(readout_k), n_keep

    def _transform(self, S):
        if self.W is None:
            return S
        d, n, C = S.shape
        return (S.reshape(d, n * C).T @ self.W.T).T.reshape(len(self.W), n, C)

    def fit(self, S, labels):
        """S: D_build axis stack (d, n, C); labels: true candidate index of every sample."""
        self.W, self.eigenvalues = fisher_projection(S, labels, self.tau, self.n_keep) if self.project else (None, None)
        P = self._transform(S)
        true, rest = true_rest(P, labels)
        self.centers, self.counts = np.unique(true, axis=1, return_counts=True)  # merge duplicate centers
        self.tree = KDTree(self.centers.T)
        false_counts = np.bincount(self.tree.query(rest.reshape(len(P), -1).T)[1], minlength=len(self.counts))
        self.D = false_counts / self.counts + 1.0
        return self

    def nearest(self, S, k=1):
        """Indices of the k nearest cells of every sample and candidate, shape (n * C, k)."""
        P = self._transform(S)
        d, n, C = P.shape
        return self.tree.query(P.reshape(d, n * C).T, k=k)[1].reshape(n * C, k)

    def score(self, S):
        """The fused score, shape (n, C): mean D of the min(readout_k, n_cells) nearest cells."""
        n, C = S.shape[1:]
        return self.D[self.nearest(S, min(self.readout_k, len(self.D)))].mean(1).reshape(n, C)


def multi_dim_cp(S_cells, labels_cells, S_recal, labels_recal, S_test, alpha):
    """Multi-Dim CP (Tawachi and Laufer-Goldshtein, 2025) with b = 1, the released algorithm of ../MDCP/multi_dim_cp.py:
    the cells of CPFF without projection, fit on D_cells; the cells are ranked by D and the best ones are selected, first
    until they hold a (n + 1)(1 - alpha) share of the D_cells true points, then one more at a time until the coverage on
    D_re-cal reaches 1 - alpha. A candidate is in the set when its nearest cell is selected and none of its coordinates
    exceeds the largest selected center along that axis; an empty set receives the candidate closest to a selected
    center. Returns the boolean test prediction sets (n_test, C)."""
    model = CPFF(project=False, readout_k=1).fit(S_cells, labels_cells)
    n_cells, order = len(model.D), np.argsort(model.D)
    level = (n_cells + 1) * (1 - alpha) / n_cells
    n_sel = int((model.counts[order].cumsum() <= np.ceil(level * n_cells)).sum())

    def sets(S, nearest, n_sel):
        d, n, C = S.shape
        chosen = np.zeros(n_cells, bool)
        chosen[order[:n_sel]] = True
        limits = model.centers[:, chosen].max(1)
        inside = chosen[nearest].reshape(n, C) & ~(S > limits[:, None, None]).any(0)
        empty = ~inside.any(1)
        if empty.any():
            dist = KDTree(model.centers[:, chosen].T).query(S[:, empty].reshape(d, -1).T)[0]
            inside[empty, dist.reshape(-1, C).argmin(1)] = True
        return inside

    nearest_recal, nearest_test = model.nearest(S_recal)[:, 0], model.nearest(S_test)[:, 0]
    rows = np.arange(len(labels_recal))
    while sets(S_recal, nearest_recal, n_sel)[rows, labels_recal].mean() < 1 - alpha and n_sel < n_cells:
        n_sel += 1
    return sets(S_test, nearest_test, n_sel)


# ------------------------------------------------------------------------------------------------- split conformal step
def conformal_quantile(scores, alpha):
    """The ceil((n + 1)(1 - alpha))-th smallest calibration score (+inf when it does not exist)."""
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.sort(scores)[k - 1] if k <= len(scores) else np.inf


def score_at(curves, y, bins):
    """Piecewise-linear value of every score curve (n, C) at its continuous label y; +inf outside the bin grid."""
    j = np.clip(np.searchsorted(bins, y, side='right') - 1, 0, len(bins) - 2)
    t = (y - bins[j]) / (bins[j + 1] - bins[j])
    rows = np.arange(len(y))
    s = curves[rows, j] * (1 - t) + curves[rows, j + 1] * t
    s[(y < bins[0]) | (y > bins[-1])] = np.inf
    return s


def intervals(curves, q, bins, y):
    """The regression prediction set {y : score_at(curve, y) <= q}, a union of intervals. Returns its total length and
    whether it contains y. An empty set is replaced by the half-bin interval around the minimum of the curve."""
    below = curves <= q
    left, right = curves[:, :-1], curves[:, 1:]
    with np.errstate(divide='ignore', invalid='ignore'):
        cross = (q - left) / (right - left)  # crossing point inside a bin, as a fraction from its left end
    inside = np.where(below[:, :-1] & below[:, 1:], 1.0,
                      np.where(below[:, :-1] ^ below[:, 1:], np.where(below[:, :-1], cross, 1.0 - cross), 0.0))
    length = (inside * np.diff(bins)).sum(1)
    s = score_at(curves, y, bins)
    covered = np.isfinite(s) & (s <= q)
    empty = ~below.any(1)
    half_bin = 0.5 * np.median(np.diff(bins))
    length[empty] = 2 * half_bin
    covered[empty] = np.abs(y[empty] - bins[curves[empty].argmin(1)]) <= half_bin
    return length, covered


def prediction_sets(curves, q):
    """Classification prediction sets {c : score <= q}; an empty set receives the class with the smallest score."""
    sets = curves <= q
    empty = ~sets.any(1)
    sets[empty, curves[empty].argmin(1)] = True
    return sets
