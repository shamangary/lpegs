"""Original RH20T color timestamp parsing and exact-index mapping."""

import pickle
from pathlib import Path

import numpy as np


def timestamp_array(value, unit="ms"):
    """Accept only a numeric vector or an explicit dictionary's color vector."""
    if isinstance(value, np.ndarray) and value.shape == () and value.dtype == object:
        value = value.item()
    if isinstance(value, dict):
        if "color" not in value:
            raise ValueError("Timestamp dictionary has no color stream")
        value = value["color"]
    a = np.asarray(value)
    if a.ndim != 1 or len(a) < 2 or a.dtype.kind not in "iuf":
        raise ValueError("Color timestamps must be a numeric one-dimensional vector")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite timestamps")
    # No inferred units. Work in extended precision to retain epoch milliseconds.
    factors = {
        "s": 1000,
        "ms": 1,
        "us": np.longdouble(1) / 1000,
        "ns": np.longdouble(1) / 1000000,
    }
    if unit not in factors:
        raise ValueError("Unsupported timestamp unit")
    ms = a.astype(np.longdouble) * factors[unit]
    rounded = np.rint(ms)
    if np.any(np.abs(ms - rounded) > 0.001):
        raise ValueError("Timestamps do not map to exact integer milliseconds")
    bounds = np.iinfo(np.int64)
    if np.any(rounded < bounds.min) or np.any(rounded > bounds.max):
        raise ValueError("Timestamp overflow")
    result = rounded.astype(np.int64)
    if not np.all(np.diff(result) > 0):
        raise ValueError("Timestamps must be strictly increasing and unique")
    return result


class NumpyTimestampUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(
                f"Forbidden timestamp pickle global: {module}.{name}"
            )
        return allowed[module, name]


def load_timestamps(path, unit="ms", allow_pickled=False):
    try:
        value = np.load(path, allow_pickle=False)
    except ValueError as e:
        if "Object arrays cannot be loaded" not in str(e):
            raise
        if not allow_pickled:
            raise ValueError(
                "Object timestamp NPY requires --allow-pickled-timestamps"
            ) from e
        with Path(path).open("rb") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError("Unsupported object NPY version")
            if shape != () or not dtype.hasobject:
                raise ValueError("Expected a scalar object NPY timestamp dictionary")
            value = NumpyTimestampUnpickler(stream).load()
    return timestamp_array(value, unit)


def exact_indices(times, wanted):
    """Find each frozen millisecond timestamp, rejecting nearest-frame substitutes."""
    indices = {}
    for stamp in wanted:
        stamp = int(stamp)
        i = int(np.searchsorted(times, stamp))
        if i == len(times) or int(times[i]) != stamp:
            raise ValueError(f"Frozen timestamp {stamp} is absent from source stream")
        indices[stamp] = i
    return indices
