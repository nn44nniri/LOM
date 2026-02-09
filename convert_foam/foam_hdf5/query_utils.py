from __future__ import annotations
from typing import Any


def decode_value(x):
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return x


def to_float_or_none(v):
    try:
        return float(v)
    except Exception:
        return None


def match_value(h5_value: str, query_value: Any, tol: float = 1e-6) -> bool:
    """
    Robust compare between HDF5 string-table values and query values.
    """
    qf = to_float_or_none(query_value)
    hf = to_float_or_none(h5_value)

    if qf is not None and hf is not None:
        return abs(qf - hf) <= tol

    return str(h5_value).strip() == str(query_value).strip()
