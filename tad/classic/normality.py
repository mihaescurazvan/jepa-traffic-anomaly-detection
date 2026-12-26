"""Models of normal driving on region descriptors. A higher score means less similar to the training data."""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import pairwise_distances
from sklearn.mixture import GaussianMixture
from sklearn.svm import OneClassSVM


class Mahalanobis:
    """Squared distance to the mean; `covariance` is full (Ledoit-Wolf shrinkage) or diagonal."""

    def __init__(self, covariance):
        self.covariance = covariance

    def fit(self, x, seed=0):
        self.mean = x.mean(0)
        self.precision = LedoitWolf().fit(x).precision_ if self.covariance == "full" else np.diag(1 / (x.var(0) + 1e-6))
        return self

    def score(self, x):
        d = x - self.mean
        return np.einsum("ij,ij->i", d @ self.precision, d)


class PCA:
    """Squared reconstruction error with a share of the principal components."""

    def __init__(self, share):
        self.share = share

    def fit(self, x, seed=0):
        self.mean = x.mean(0)
        _, vectors = np.linalg.eigh(np.cov(x, rowvar=False))
        self.basis = vectors[:, -max(round(self.share * x.shape[1]), 1):]
        return self

    def score(self, x):
        d = x - self.mean
        return np.maximum((d ** 2).sum(1) - ((d @ self.basis) ** 2).sum(1), 0)


def nearest_distances(x, bank, k):
    """Euclidean distances (n, k) to the k nearest vectors of the bank, sorted."""
    square = (bank ** 2).sum(1)
    d = square - 2 * (x @ bank.T)
    d = np.sort(np.partition(d, k - 1, axis=1)[:, :k], axis=1) + (x ** 2).sum(1)[:, None]
    return np.sqrt(np.maximum(d, 0))


class KNN:
    """Mean distance to the k nearest training vectors."""

    def __init__(self, k):
        self.k = k

    def fit(self, x, seed=0):
        self.bank = x
        return self

    def score(self, x):
        return nearest_distances(x, self.bank, self.k).mean(1)


class GMM:
    """Negative log-likelihood of a Gaussian mixture with diagonal covariances."""

    def __init__(self, components):
        self.components = components

    def fit(self, x, seed=0):
        self.model = GaussianMixture(self.components, covariance_type="diag", reg_covar=1e-3, max_iter=100,
                                     random_state=seed).fit(x)
        return self

    def score(self, x):
        return -self.model.score_samples(x)


class SVM:
    """One-class SVM with a Gaussian kernel; its width is the median squared distance of the training data."""

    def __init__(self, nu, limit=20_000):
        self.nu, self.limit = nu, limit

    def fit(self, x, seed=0):
        x = x[np.random.default_rng(seed).permutation(len(x))[:self.limit]]
        d = pairwise_distances(x[:2000], metric="sqeuclidean")
        self.model = OneClassSVM(nu=self.nu, gamma=1 / np.median(d[np.triu_indices_from(d, 1)])).fit(x)
        return self

    def score(self, x):
        return -self.model.decision_function(x)


# two values per model, the simpler one first; sources in docs/code_guide.md
MODELS = {
    "mahalanobis": {"diagonal": lambda: Mahalanobis("diagonal"), "full": lambda: Mahalanobis("full")},
    "pca": {"q10": lambda: PCA(0.1), "q50": lambda: PCA(0.5)},
    "knn": {"k1": lambda: KNN(1), "k5": lambda: KNN(5)},
    "gmm": {"K5": lambda: GMM(5), "K64": lambda: GMM(64)},
    "svm": {"nu0.1": lambda: SVM(0.1), "nu0.01": lambda: SVM(0.01)},
}


def score_settings(model, settings, train, x, seed=0, chunk=2000):
    """Yields (setting, scores of x) of one model; x is scored in chunks to limit the memory."""
    if model == "knn":  # one search serves all values of k
        ks = {s: MODELS[model][s]().k for s in settings}
        d = np.concatenate([nearest_distances(x[i:i + chunk], train, max(ks.values())) for i in range(0, len(x), chunk)])
        for s, k in ks.items():
            yield s, d[:, :k].mean(1)
        return
    for s in settings:
        m = MODELS[model][s]().fit(train.astype(float), seed)
        yield s, np.concatenate([m.score(x[i:i + 50_000].astype(float)) for i in range(0, len(x), 50_000)])
