"""A deliberately small example of an opt-in NumPy adapter."""

import numpy as np

from blood_bridge import Unsupported, dispatch


def var(stats, a, *, mode="hybrid", **kwargs):
    """Use Blood for eligible sample variance. NumPy owns all other semantics."""

    def kernel():
        if (
            type(a) is not np.ndarray
            or a.ndim != 1
            or a.dtype != np.float64
            or a.size < 2
            or set(kwargs) != {"ddof"}
            or type(kwargs["ddof"]) is not int
            or kwargs["ddof"] != 1
            or not np.isfinite(a).all()
        ):
            raise Unsupported("Only finite float64 sample variance is eligible")
        return np.float64(stats.variance(a))

    return dispatch(kernel, lambda: np.var(a, **kwargs), mode=mode, name="var")
