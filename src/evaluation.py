"""Shared regression metrics used by training and evaluation scripts."""
import numpy as np


# Edit this list to match the module lectures. A model named here is compared but never deployed.
TAUGHT_IN_LECTURES = ("Median", "Hotel median", "Linear Regression", "Decision Tree",
                      "Random Forest", "Gradient Boosting")


def select_final(scores):
    """The model with the lowest mean MAE among those not taught in the lectures."""
    eligible = {name: float(mae) for name, mae in scores.items() if name not in TAUGHT_IN_LECTURES}
    chosen = min(eligible, key=eligible.get)
    return chosen, {"rule": "lowest mean MAE among models not taught in the lectures",
                    "scores": {name: float(mae) for name, mae in scores.items()},
                    "eligible": sorted(eligible, key=eligible.get),
                    "taught_in_lectures": list(TAUGHT_IN_LECTURES)}


def regression_metrics(actual, predicted):
    """Return LKR errors, R2, MAPE, and within-tolerance rates.

    MAPE and relative-error percentages exclude zero targets, whose percentage error
    is undefined. The excluded count is returned so the denominator is transparent.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("actual and predicted must be non-empty arrays with matching shapes")

    error = predicted - actual
    absolute_error = np.abs(error)
    nonzero = actual != 0
    relative_error = absolute_error[nonzero] / np.abs(actual[nonzero])
    total = np.sum((actual - actual.mean()) ** 2)

    return {
        "MAE": float(absolute_error.mean()),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "R2": float(1 - np.sum(error ** 2) / total) if total > 0 else None,
        "MAPE_pct": float(relative_error.mean() * 100) if relative_error.size else None,
        "within_10_pct": float(np.mean(relative_error <= 0.10) * 100)
        if relative_error.size else None,
        "within_20_pct": float(np.mean(relative_error <= 0.20) * 100)
        if relative_error.size else None,
        "mape_n": int(relative_error.size),
        "zero_target_count": int((~nonzero).sum()),
    }
