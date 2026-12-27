"""K-Means, DBSCAN and single-linkage clustering written with NumPy only.

The classes follow scikit-learn's ``fit`` / ``fit_predict`` / ``labels_``
conventions. They favour readability over speed: DBSCAN and single linkage
use O(n^2) memory.
"""

from collections import deque

import numpy as np


def _squared_distances(A, B):
    """Squared Euclidean distance between every row of A and every row of B."""
    return ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)


class _Clusterer:
    def fit_predict(self, X):
        return self.fit(X).labels_


class KMeans(_Clusterer):
    """Lloyd's algorithm with k-means++ seeding and several restarts."""

    def __init__(self, n_clusters=8, n_init=10, max_iter=300, tol=1e-4,
                 random_state=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _init_centers(self, X, rng):
        """k-means++: sample each new center proportionally to D(x)^2."""
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, self.n_clusters):
            d2 = _squared_distances(X, np.array(centers)).min(axis=1)
            total = d2.sum()
            # total == 0: every point already coincides with a center.
            p = d2 / total if total > 0 else None
            centers.append(X[rng.choice(len(X), p=p)])
        return np.array(centers)

    def _update_centers(self, X, labels, d2):
        centers = np.empty((self.n_clusters, X.shape[1]))
        # An empty cluster takes over one of the points worst served so far.
        farthest = iter(np.argsort(d2[np.arange(len(X)), labels])[::-1])
        for k in range(self.n_clusters):
            members = X[labels == k]
            centers[k] = members.mean(axis=0) if len(members) else X[next(farthest)]
        return centers

    def _lloyd(self, X, centers, tol):
        for n_iter in range(1, self.max_iter + 1):
            d2 = _squared_distances(X, centers)
            new_centers = self._update_centers(X, d2.argmin(axis=1), d2)
            shift = ((new_centers - centers) ** 2).sum()
            centers = new_centers
            if shift <= tol:
                break
        d2 = _squared_distances(X, centers)
        labels = d2.argmin(axis=1)
        inertia = d2[np.arange(len(X)), labels].sum()
        return inertia, labels, centers, n_iter

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if not 1 <= self.n_clusters <= len(X):
            raise ValueError("n_clusters must be between 1 and the number of samples")
        rng = np.random.default_rng(self.random_state)
        tol = self.tol * X.var(axis=0).mean()  # scale-independent tolerance
        runs = (self._lloyd(X, self._init_centers(X, rng), tol)
                for _ in range(self.n_init))
        best = min(runs, key=lambda run: run[0])
        self.inertia_, self.labels_, self.cluster_centers_, self.n_iter_ = best
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return _squared_distances(X, self.cluster_centers_).argmin(axis=1)


class DBSCAN(_Clusterer):
    """Density clustering: breadth-first expansion from core points.

    A core point has at least ``min_samples`` points (itself included) within
    ``eps``. Noise is labelled -1. A border point reachable from two clusters
    goes to the one expanded first, so it depends on the order of the rows.
    """

    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        within = _squared_distances(X, X) <= self.eps ** 2
        neighbors = [np.flatnonzero(row) for row in within]
        is_core = within.sum(axis=1) >= self.min_samples

        labels = np.full(len(X), -1)
        cluster = 0
        for seed in np.flatnonzero(is_core):
            if labels[seed] != -1:
                continue
            labels[seed] = cluster
            queue = deque([seed])
            while queue:
                for j in neighbors[queue.popleft()]:
                    if labels[j] == -1:
                        labels[j] = cluster
                        if is_core[j]:  # border points do not expand
                            queue.append(j)
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        return self


class SingleLinkage(_Clusterer):
    """Agglomerative single linkage, computed through a minimum spanning tree.

    Merging the two closest clusters repeatedly is Kruskal's algorithm, so
    cutting the ``n_clusters - 1`` longest MST edges gives the same partition.
    """

    def __init__(self, n_clusters=2):
        self.n_clusters = n_clusters

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n = len(X)
        if not 1 <= self.n_clusters <= n:
            raise ValueError("n_clusters must be between 1 and the number of samples")
        d2 = _squared_distances(X, X)

        # Prim's algorithm: grow the tree one nearest outside point at a time.
        in_tree = np.zeros(n, dtype=bool)
        in_tree[0] = True
        best, parent = d2[0].copy(), np.zeros(n, dtype=int)
        edges = []  # (length, inside, outside)
        for _ in range(n - 1):
            j = int(np.argmin(np.where(in_tree, np.inf, best)))
            edges.append((best[j], parent[j], j))
            in_tree[j] = True
            closer = d2[j] < best
            best[closer], parent[closer] = d2[j][closer], j

        # Keep the shortest n - n_clusters edges and label the components.
        root = list(range(n))

        def find(i):
            while root[i] != i:
                root[i] = root[root[i]]
                i = root[i]
            return i

        for _, a, b in sorted(edges)[: n - self.n_clusters]:
            root[find(a)] = find(b)
        self.labels_ = np.unique([find(i) for i in range(n)], return_inverse=True)[1]
        return self
