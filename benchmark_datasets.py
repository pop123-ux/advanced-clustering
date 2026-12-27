"""The three synthetic benchmarks, shared by the notebook, the plots and the tests."""

import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def load_benchmarks(rng=None):
    """Return {name: (X, y)} for moons, circles and blobs with outliers.

    ``rng`` draws the uniform outliers (label -1). Pass ``np.random`` to use and
    advance the global state; the default is a fresh generator seeded with 42.
    """
    rng = np.random.RandomState(RANDOM_STATE) if rng is None else rng

    X_moons, y_moons = make_moons(n_samples=600, noise=0.08, random_state=RANDOM_STATE)
    X_circles, y_circles = make_circles(
        n_samples=600, factor=0.5, noise=0.05, random_state=RANDOM_STATE)
    X_blobs, y_blobs = make_blobs(
        n_samples=500, centers=[(2, -2), (2, 2), (-2, -2)],
        cluster_std=[0.7, 0.8, 0.6], random_state=RANDOM_STATE)

    X_blobs = StandardScaler().fit_transform(X_blobs)
    outliers = rng.uniform(low=-4, high=4, size=(40, 2))

    return {
        "moons": (StandardScaler().fit_transform(X_moons), y_moons),
        "circles": (StandardScaler().fit_transform(X_circles), y_circles),
        "blobs_outliers": (
            np.vstack([X_blobs, outliers]),
            np.concatenate([y_blobs, np.full(len(outliers), -1)]),
        ),
    }
