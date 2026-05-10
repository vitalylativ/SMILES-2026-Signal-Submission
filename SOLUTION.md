# Solution

## Reproducibility

I used Python 3.11. From a clean checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python applicant_solution.py
```

`applicant_solution.py` downloads `challenge.mat` if it is missing and writes
`results.json`.

My final run:

```text
=== Baseline ===
  ch0: 3.98 dB
  ch1: 4.86 dB
  ch2: 3.49 dB
  ch3: 3.74 dB
  Metric [baseline]: 4.02 dB

=== Your Solution ===
  ch0: 12.10 dB
  ch1: 10.75 dB
  ch2: 12.42 dB
  ch3: 11.69 dB
  Metric [yours]: 11.74 dB
```

## Approach

The task gives a useful model:

```text
rx = s + I + eta
I  = F_c(TX) + E
```

So instead of trying a generic denoiser, I estimated the two interference pieces
the scorer expects:

```text
I_hat = F_hat_c(TX) + E_hat
```

`F_hat_c(TX)` comes from the provided `fit_tx_prediction` helper. `E_hat` uses
the same rank-1 coherent component that the scorer uses when it decomposes the
removed signal:

```text
E_hat[n, c] = z[n] * a[c]
```

The final method is short:

```text
1. Estimate E_hat as the strongest rank-1 mode in filtered rx.
2. Fit F_hat_c(TX) on rx with E_hat removed.
3. Fit two complex gains per RX channel:

   filt(rx) ~= a * filt(tx_prediction)
              + b * filt(rank1_prediction)

4. Return rx - I_hat.
```

The order matters for the scorer. Estimating the rank-1 part first, then fitting
the TX model on `rx - E_hat`, gave a removed signal that the scorer could
re-decompose cleanly. The final least-squares polish only adjusts the amount and
phase of those two allowed components in the scorer's band.

## Experiments

| Method | Result | Takeaway |
|---|---:|---|
| `rx_hat = 0` | 0 dB | Invalid; removes arbitrary signal. |
| TX-only baseline | 4.02 dB | Starting point. |
| TX first, then rank-1 residual | 7.01 dB | Valid, but still <8 dB. |
| Rank-1 first, then TX, no polish | 8.12 dB | Valid; shows the ordering is important. |
| TX first, then rank-1, then polish | 0 dB | Failed residual guard. |
| Rank-1 first, then TX, then polish | 11.74 dB | Final method. |
| Rank-2/3 shared subtraction | 0 dB | Invalid; scorer doesn't allow it. |
