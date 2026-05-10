import json
import gdown
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from task_and_baseline import baseline, build_task_helpers

# Download the dataset
url = "https://drive.google.com/file/d/1BBHVSI4KB-B8OX46eN1Nm4ARCeq6Rui4/view?usp=sharing"
downloaded_file = "challenge.mat"
if not Path(downloaded_file).exists():
    gdown.download(url, downloaded_file, quiet=False)

data = loadmat("challenge.mat", simplify_cells=True)
tx = data["tx"].astype(np.complex128)
rx = data["rx"].astype(np.complex128)
Fs = float(data["Fs"])
N, _ = tx.shape

tx_n = tx / (np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + 1e-30)
helpers = build_task_helpers(tx_n, Fs, N)


def _band_matrix(x):
    score_filter = helpers["score_filter"]
    return np.column_stack([score_filter(x[:, ch]) for ch in range(x.shape[1])])


def _rank1_from_band_matrix(band_matrix):
    cov = band_matrix.conj().T @ band_matrix / band_matrix.shape[0]
    _, vecs = np.linalg.eigh(cov)
    shared = band_matrix @ vecs[:, -1]
    denom = np.vdot(shared, shared) + 1e-30
    return np.column_stack(
        [
            (np.vdot(shared, band_matrix[:, ch]) / denom) * shared
            for ch in range(band_matrix.shape[1])
        ]
    )


def _adapt_coefs_LS(rx, tx_pred, shared_pred):
    """Per-channel least squares over tx projection and rank-1 components of RX."""
    target = _band_matrix(rx)
    tx_band = _band_matrix(tx_pred)
    shared_band = _band_matrix(shared_pred)
    pred = np.empty_like(rx)

    for ch in range(rx.shape[1]):
        basis = np.column_stack([tx_band[:, ch], shared_band[:, ch]])
        coef, *_ = np.linalg.lstsq(basis, target[:, ch], rcond=None)
        pred[:, ch] = coef[0] * tx_pred[:, ch] + coef[1] * shared_pred[:, ch]
    return pred


def your_canceller(tx_n, rx):
    fit_tx_prediction = helpers["fit_tx_prediction"]

    shared_pred = _rank1_from_band_matrix(_band_matrix(rx))
    tx_pred = fit_tx_prediction(rx - shared_pred)
    predicted_interference = _adapt_coefs_LS(rx, tx_pred, shared_pred)
    return rx - predicted_interference


print("\n=== Baseline ===")
baseline_reds, baseline_avg = helpers["score"](
    rx, baseline(tx_n, rx, helpers["fit_tx_prediction"]), label="baseline"
)

print("=== Your Solution ===")
yours_reds, yours_avg = helpers["score"](rx, your_canceller(tx_n, rx), label="yours")

results = {
    "baseline": {
        "per_channel_db": baseline_reds,
        "average_db": baseline_avg,
    },
    "yours": {
        "per_channel_db": yours_reds,
        "average_db": yours_avg,
    },
}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
