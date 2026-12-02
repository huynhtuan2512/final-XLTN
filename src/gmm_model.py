"""A small, explicit EM implementation for standalone Gaussian mixtures."""

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans


class GaussianMixtureEM:
    """Fit a Gaussian mixture and retain per-iteration log-likelihood values.

    For component k and observation x, responsibilities are proportional to
    pi_k N(x | mu_k, Sigma_k). The M-step uses their weighted sufficient
    statistics to update pi, mu, and Sigma.
    """

    def __init__(
        self,
        n_components: int = 2,
        covariance_type: str = "diag",
        max_iter: int = 100,
        tol: float = 1e-3,
        reg_covar: float = 1e-5,
        random_state: int = 42,
    ) -> None:
        if n_components < 1 or max_iter < 1 or tol < 0 or reg_covar <= 0:
            raise ValueError("Invalid GaussianMixtureEM configuration")
        if covariance_type not in {"full", "diag", "spherical", "tied"}:
            raise ValueError("covariance_type must be full, diag, spherical, or tied")
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.weights_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covariances_: np.ndarray | None = None
        self.log_likelihood_history_: list[float] = []
        self.converged_ = False

    def _component_log_prob(self, data: np.ndarray) -> np.ndarray:
        assert self.means_ is not None
        assert self.covariances_ is not None
        assert self.weights_ is not None
        n_features = data.shape[1]
        output = np.empty((len(data), self.n_components), dtype=np.float64)
        for component in range(self.n_components):
            difference = data - self.means_[component]
            if self.covariance_type == "full":
                covariance = self.covariances_[component]
                sign, log_determinant = np.linalg.slogdet(covariance)
                if sign <= 0:
                    raise FloatingPointError("Covariance matrix is not positive definite")
                solved = np.linalg.solve(covariance, difference.T).T
                mahalanobis = np.einsum("ij,ij->i", difference, solved)
            elif self.covariance_type == "diag":
                variance = self.covariances_[component]
                log_determinant = np.log(variance).sum()
                mahalanobis = (difference * difference / variance).sum(axis=1)
            elif self.covariance_type == "spherical":
                variance = float(self.covariances_[component])
                log_determinant = n_features * np.log(variance)
                mahalanobis = (difference * difference).sum(axis=1) / variance
            else:
                covariance = self.covariances_
                sign, log_determinant = np.linalg.slogdet(covariance)
                if sign <= 0:
                    raise FloatingPointError("Covariance matrix is not positive definite")
                solved = np.linalg.solve(covariance, difference.T).T
                mahalanobis = np.einsum("ij,ij->i", difference, solved)
            output[:, component] = (
                np.log(max(self.weights_[component], np.finfo(float).tiny))
                - 0.5 * (n_features * np.log(2.0 * np.pi) + log_determinant + mahalanobis)
            )
        return output

    def score_samples(self, data: np.ndarray) -> np.ndarray:
        """Return log p(x) for each row in data."""
        self._validate_data(data)
        if self.means_ is None or self.weights_ is None:
            raise RuntimeError("The mixture has not been fitted")
        return logsumexp(self._component_log_prob(data), axis=1)

    def _validate_data(
        self, data: np.ndarray, require_component_count: bool = False
    ) -> np.ndarray:
        values = np.asarray(data, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("data must be a non-empty two-dimensional array")
        if not np.isfinite(values).all():
            raise ValueError("data must contain only finite values")
        if require_component_count and values.shape[0] < max(2, self.n_components):
            raise ValueError("Need at least one observation per Gaussian component")
        return values

    def fit(self, data: np.ndarray) -> "GaussianMixtureEM":
        values = self._validate_data(data, require_component_count=True)
        n_samples, n_features = values.shape
        init = KMeans(
            n_clusters=self.n_components,
            n_init=5,
            random_state=self.random_state,
        ).fit(values)
        self.means_ = init.cluster_centers_.astype(np.float64)
        global_covariance = np.cov(values, rowvar=False)
        if n_features == 1:
            global_covariance = np.array([[float(global_covariance)]])
        global_covariance = np.atleast_2d(global_covariance) + self.reg_covar * np.eye(n_features)
        if self.covariance_type == "full":
            self.covariances_ = np.repeat(global_covariance[None, :, :], self.n_components, axis=0)
        elif self.covariance_type == "diag":
            self.covariances_ = np.repeat(np.diag(global_covariance)[None, :], self.n_components, axis=0)
        elif self.covariance_type == "spherical":
            self.covariances_ = np.full(
                self.n_components, np.diag(global_covariance).mean(), dtype=np.float64
            )
        else:
            self.covariances_ = global_covariance
        self.weights_ = np.full(self.n_components, 1.0 / self.n_components)
        self.log_likelihood_history_ = []
        self.converged_ = False

        for _ in range(self.max_iter):
            component_log_prob = self._component_log_prob(values)
            log_norm = logsumexp(component_log_prob, axis=1, keepdims=True)
            responsibilities = np.exp(component_log_prob - log_norm)
            effective_counts = responsibilities.sum(axis=0)

            # Components with negligible mass are reseeded at poorly explained
            # observations instead of dividing by an almost-zero count.
            weak = effective_counts < max(1e-6 * n_samples, 1e-8)
            if weak.any():
                worst_samples = np.argsort(log_norm[:, 0])
                for rank, component in enumerate(np.flatnonzero(weak)):
                    self.means_[component] = values[worst_samples[rank % n_samples]]
                    responsibilities[:, component] = 0.0
                    responsibilities[worst_samples[rank % n_samples], component] = 1.0
                effective_counts = responsibilities.sum(axis=0)

            self.weights_ = np.maximum(effective_counts / effective_counts.sum(), 1e-8)
            self.weights_ /= self.weights_.sum()
            self.means_ = (responsibilities.T @ values) / effective_counts[:, None]
            differences = values[:, None, :] - self.means_[None, :, :]

            if self.covariance_type == "full":
                covariances = []
                for component in range(self.n_components):
                    weighted = differences[:, component, :] * np.sqrt(
                        responsibilities[:, component : component + 1]
                    )
                    covariance = weighted.T @ weighted / effective_counts[component]
                    covariances.append(covariance + self.reg_covar * np.eye(n_features))
                self.covariances_ = np.stack(covariances)
            elif self.covariance_type == "diag":
                variances = (
                    responsibilities[:, :, None] * differences * differences
                ).sum(axis=0) / effective_counts[:, None]
                self.covariances_ = np.maximum(variances, self.reg_covar)
            elif self.covariance_type == "spherical":
                variances = (
                    responsibilities[:, :, None] * differences * differences
                ).sum(axis=(0, 2)) / (effective_counts * n_features)
                self.covariances_ = np.maximum(variances, self.reg_covar)
            else:
                covariance = np.zeros((n_features, n_features), dtype=np.float64)
                for component in range(self.n_components):
                    weighted = differences[:, component, :] * np.sqrt(
                        responsibilities[:, component : component + 1]
                    )
                    covariance += weighted.T @ weighted
                self.covariances_ = (
                    covariance / effective_counts.sum() + self.reg_covar * np.eye(n_features)
                )

            likelihood = float(logsumexp(self._component_log_prob(values), axis=1).sum())
            self.log_likelihood_history_.append(likelihood)
            if len(self.log_likelihood_history_) > 1:
                improvement = likelihood - self.log_likelihood_history_[-2]
                if abs(improvement) <= self.tol * (1.0 + abs(self.log_likelihood_history_[-2])):
                    self.converged_ = True
                    break
        return self
