"""Money is integer minor units (cents/centavos). Floats only appear in features."""
from __future__ import annotations

import numpy as np


def to_cents(x) -> np.ndarray:
    """Round half away from zero to integer cents. Works on scalars and arrays."""
    a = np.asarray(x, dtype=float) * 100.0
    return (np.sign(a) * np.floor(np.abs(a) + 0.5)).astype(np.int64)


def split_cents(total: int, n: int) -> list[int]:
    """Split total into n parts that sum exactly to total.

    Brazilian acquirers put the rounding remainder on the first instalment,
    so part 1 carries total - (n-1)*floor(total/n).
    """
    if n <= 1:
        return [int(total)]
    base = total // n
    return [int(total - base * (n - 1))] + [int(base)] * (n - 1)
