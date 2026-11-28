"""How many scenes a level needs (endgame E2): a learning curve and a stopping rule.

The perception CNN is trained on nested whole-scene subsets (``train-perception
--train-scenes``) and scored on the level's fixed test scenes with the standard metrics (ADR
0040). The detection error (1 - detection rate) against the number of train scenes n is fit
with ``error(n) = a * n**-b + c`` (Cortes et al. 1994; Hestness et al. 2017).

**Stopping rule, set before the curve was run:** a level has enough scenes at n when doubling
them is predicted to gain less than 1 point of detection, or less than the half-width of the
test set's own scene-bootstrapped interval, whichever is larger. Otherwise ``scenes_needed``
is the smallest n (doubling from the largest measured) where that holds.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import curve_fit  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

MIN_GAIN = 0.01


def _law(n: NDArray[np.float64], a: float, b: float, c: float) -> NDArray[np.float64]:
    return a * np.power(n, -b) + c


@dataclass(frozen=True)
class PowerLaw:
    a: float
    b: float
    floor: float

    def predict(self, n: float) -> float:
        return float(self.a * n ** (-self.b) + self.floor)


def fit_power_law(n: NDArray[np.floating], error: NDArray[np.floating]) -> PowerLaw:
    """Least-squares fit of ``a * n**-b + c`` with a, b, c >= 0."""
    x = np.asarray(n, np.float64)
    y = np.asarray(error, np.float64)
    start = (
        max(float(y[0] - y[-1]), 1e-3) * float(x[0]) ** 0.5,
        0.5,
        max(float(y.min()) * 0.5, 0.0),
    )
    values, _ = curve_fit(  # pyright: ignore[reportUnknownVariableType]
        _law, x, y, p0=start, bounds=([0.0, 0.0, 0.0], [np.inf, 3.0, 1.0]), maxfev=20000
    )
    a, b, c = (float(v) for v in values)  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
    return PowerLaw(a, b, c)


def stopping_decision(fit: PowerLaw, largest: float, *, half_width: float) -> dict[str, Any]:
    """Whether ``largest`` train scenes are enough under the stopping rule, and if not, how
    many (doubling) would be."""
    threshold = max(MIN_GAIN, half_width)
    gain = fit.predict(largest) - fit.predict(2 * largest)
    needed = largest
    while fit.predict(needed) - fit.predict(2 * needed) >= threshold and needed < 2**20:
        needed *= 2
    return {
        "stop": bool(gain < threshold),
        "gain_from_doubling": float(gain),
        "threshold": float(threshold),
        "scenes_needed": int(needed),
        "fit": {"a": fit.a, "b": fit.b, "floor": fit.floor},
    }
