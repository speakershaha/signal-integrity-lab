# Signal Integrity Lab

[中文快速上手](QUICKSTART.zh-CN.md) · Python 3.12 · NumPy · Synthetic signals only

**Should a locator report one delay when two reflections overlap?** At 5 GHz, two simulated echoes 35 ps apart produce a plausible **1315.81 ps** estimate. The true delays are **1300 and 1335 ps**. The residual check misses this pair, even without noise.

![Residual versus echo separation at two bandwidths, alongside a paired comparison of false reports and accepted delay error](comparison.svg)

```sh
python -m pip install --only-binary=:all: --no-deps -r requirements.txt
python lab.py demo --gap 35
python lab.py
python -m unittest -v
python figure.py --check
```

Run from this directory in a Python 3.12 environment. With NumPy 2.3.5 already installed, skip the install line for a fully offline run. Use `python figure.py` to regenerate the SVG from the solver and the 480 trial results.

## Try to break the estimate

The demo defaults to the residual rule at 5 GHz. A 400 ps reference marker and a 1700 ps echo give a relative round-trip delay of 1300 ps. A nonzero gap adds a second, same-sign echo. The demo adds no noise and uses the same decision thresholds as the noisy comparison.

| Command | Expected result | Exit |
|---|---|---:|
| `python lab.py demo` | Single echo, 1300 ps | 0 |
| `python lab.py demo --gap 35` | Merged pair, 1315.81 ps, residual 2.994 | 0 |
| `python lab.py demo --gap 64` | Ambiguous, no delay, residual 9.712 | 3 |
| `python lab.py demo --gap 64 --method ratio` | Peak ratio accepts a pair | 0 |
| `python lab.py demo --band 2 --gap 64` | Merged pair, 1328.99 ps | 0 |
| `python lab.py demo --fault nan` | Non-finite sample, no delay | 2 |
| `python lab.py demo --fault grid` | Duplicate frequency, no delay | 2 |

A zero demo exit means the rule reported a delay. It can still be wrong. Exit 2 covers invalid arguments and invalid inputs. Exit 3 covers ambiguous or weak signals. The comparison, unit tests and figure check exit nonzero on execution failure, failed assertions or a stale figure, respectively.

## Read the comparison

The two rules use identical spectra and the same fitted delay. They differ in **which estimates they release**. Both require a reference marker and a response at least four times the fixed-delay projection noise scale.

- **Peak ratio** rejects a secondary local maximum above 65% of the primary amplitude outside a radius of 500 / B ps, where B is the frequency limit in GHz.
- **Residual** subtracts the best single-echo template at the fitted peak, then rejects if the largest absolute residual projection exceeds four noise units. A small residual cannot establish uniqueness.

| Rule | Within 25 ps | Over 25 ps | Rejected singles | False reports on 320 negatives | Accepted single MAE | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Peak ratio | 119 | 5 | 36 | 81 | 6.121 ps | 466 |
| Residual | 122 | 5 | 33 | 1 | 6.187 ps | 63 |

Of 160 single echoes, the rules accept 124 and 127 respectively. Mean absolute error (MAE) uses those different accepted sets. **The residual rule reduces false reports in this mix while its accepted MAE rises slightly.** It rejects all 160 simulated pairs but reports one empty case. Removing both pair groups reverses the cost comparison to 61 versus 63. The illustrative cost assigns 5 to each false or out-of-tolerance report, 1 to each rejected single and 0 otherwise.

### Reproduce the assumptions

[lab.py](lab.py) uses NumPy's default generator with seed `93202`. At each of 2 and 5 GHz, it draws 40 realizations for each of six conditions. The two positive conditions are strong and weak singles (amplitudes 0.06 and 0.006). Negatives are empty responses, missing references, and pairs with gaps of 320 / B or 1600 / B ps (amplitudes 0.06 and 0.05). A negative requires withholding a unique delay. The 35 ps counterexample is separate from these trials.

The common reference delay is uniform over 250–550 ps. The first relative echo delay is uniform over 850–2300 ps. Response polarity is random, the reference amplitude is 0.35 when present, and each real and imaginary component receives independent Gaussian noise with standard deviation 0.025. Thresholds were chosen on a separate 192-trial synthetic development set (seed `93101`) and are fixed here. These 480 previously examined trials are regression cases. Their mix does not estimate field prevalence.

[locator.py](locator.py) projects K complex bins onto real-amplitude delay templates using a zero-padded inverse real FFT. It searches 0–800 ps for the reference and 600–3500 ps for the response, then fits a quadratic around each interior peak. The result is the difference between those delays. The 6.25 ps grid is an interpolation step. It does not establish two-echo resolution. Scores use 0.025 / √K at one delay. Searching many delays changes the false-alarm probability.

## Python interface

```python
from lab import example
from locator import locate

result = locate(*example(band=5, gap=64), method="residual")
print(result.status, result.delay_ps)  # ambiguous None
```

Supply three aligned 1D arrays to `locate(f_ghz, reference, response)`. Use float64 frequencies in 0.01 GHz increments starting at 0.01 and ending at 2 or 5 GHz, and complex spectra with both quadratures. The grid tolerance is 1e-12 GHz per bin. Masked, non-finite, constant, malformed and one-bin-only signals are rejected. Only `report` carries a delay. On `invalid_input`, `low_signal` or `ambiguous`, clear any previous position.

## Scope and provenance

This is a synthetic signal-processing exercise. The reference subtraction assumes shared timing. It does not implement full fixture de-embedding, evaluate instruments or establish standards compliance. No measured traces, commercial models or third-party signal files are included. [NumPy](https://numpy.org/) is an external dependency. Its [license](https://github.com/numpy/numpy/blob/v2.3.5/LICENSE.txt) applies to NumPy. This project has no selected license.

AI generated the implementation, tests, figure and documentation and ran the local CPU checks. The owner has not independently verified them or collected hardware measurements.
