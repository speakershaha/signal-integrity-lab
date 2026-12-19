"""Two reporting rules for synthetic reflection spectra. GHz in, ps out."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

FFT_LENGTH = 16_000
STEP_PS = 6.25
NOISE_SD = 0.025  # Each real or imaginary component, before projection.
MIN_STRENGTH = 4.0
MAX_RATIO = 0.65
MAX_RESIDUAL = 4.0
REF_END = 128  # 800 ps
START, END = 96, 560  # 600 to 3500 ps, inclusive
Method = Literal["ratio", "residual"]


@dataclass(frozen=True)
class Decision:
    """Only a report carries a delay. Scores are diagnostics, not probabilities."""

    status: Literal["report", "low_signal", "ambiguous", "invalid_input"]
    delay_ps: float | None = None
    residual_sigma: float | None = None
    secondary_ratio: float | None = None


def _validate(f, reference, response):
    if any(np.ma.isMaskedArray(x) for x in (f, reference, response)):
        raise ValueError("masked data")
    f, reference, response = map(np.asarray, (f, reference, response))
    if (f.ndim != 1 or f.size not in (200, 500)
            or reference.shape != f.shape or response.shape != f.shape):
        raise ValueError("expected three aligned vectors")
    if f.dtype.kind != "f" or reference.dtype.kind != "c" or response.dtype.kind != "c":
        raise ValueError("expected floating frequencies and complex spectra")

    f = f.astype(np.float64)
    spectra = [x.astype(np.complex128) for x in (reference, response)]
    if not all(np.isfinite(x).all() for x in [f, *spectra]):
        raise ValueError("non-finite input")
    if not np.allclose(f, np.arange(1, f.size + 1) / 100, atol=1e-12, rtol=0):
        raise ValueError("expected 10 MHz steps from 10 MHz")
    for x in spectra:
        if (np.count_nonzero(x) < 2 or np.all(x == x[0])
                or not x.real.any() or not x.imag.any()):
            raise ValueError("degenerate spectrum for this fixture")
        # Leave arithmetic headroom. This is not a physical amplitude test.
        if np.abs(x).max() > np.sqrt(np.finfo(float).max) / FFT_LENGTH:
            raise ValueError("unsafe dynamic range")
    return f, *spectra


def _project(z):
    """Mean real projection on a delay grid. No DC term, K positive bins."""
    h = np.fft.irfft(np.r_[0, z], n=FFT_LENGTH)
    return h[:END + 2] * (FFT_LENGTH / (2 * len(z)))


def _peak(h, start, end):
    k = start + int(np.abs(h[start:end + 1]).argmax())
    if k in (start, end):
        return k * STEP_PS
    left, mid, right = np.abs(h[k - 1:k + 2])
    offset = 0.0
    if mid > min(left, right):
        offset = 0.5 * (left - right) / (left - 2 * mid + right)
    return (k + offset) * STEP_PS


def _fit(f, reference, response):
    hr, h = _project(reference), _project(response)
    anchor = _peak(hr, 0, REF_END)
    peak = _peak(h, START, END)
    template = np.exp(-2j * np.pi * f * peak / 1000)
    amplitude = (response * template.conj()).real.mean()
    sigma = NOISE_SD / np.sqrt(len(f))
    strength = min(abs(amplitude), np.abs(hr[:REF_END + 1]).max()) / sigma

    # Exclude local maxima within one nominal first-zero radius.
    mag = np.abs(h)
    maxima = np.flatnonzero((mag[1:-1] >= mag[:-2]) & (mag[1:-1] > mag[2:])) + 1
    outside = maxima[(maxima >= START) & (maxima <= END)
                     & (abs(maxima * STEP_PS - peak) >= 500 / f[-1])]
    ratio = mag[outside].max(initial=0) / max(abs(amplitude), 1e-15)

    residual = _project(response - amplitude * template)
    residual_score = np.abs(residual[START:END + 1]).max() / sigma
    return anchor, peak, strength, ratio, residual_score


def _decide(method, anchor, peak, strength, ratio, residual):
    scores = (anchor, peak, strength, ratio, residual)
    if (not np.isfinite(scores).all() or not 0 <= anchor <= 800
            or not 600 <= peak <= 3500 or min(strength, ratio, residual) < 0):
        return Decision("invalid_input")
    diagnostics = dict(residual_sigma=float(residual), secondary_ratio=float(ratio))
    if strength < MIN_STRENGTH:
        return Decision("low_signal", **diagnostics)
    if ((method == "ratio" and ratio > MAX_RATIO)
            or (method == "residual" and residual > MAX_RESIDUAL)):
        return Decision("ambiguous", **diagnostics)
    if peak <= anchor:
        return Decision("invalid_input")
    return Decision("report", float(peak - anchor), **diagnostics)


def locate(f_ghz, reference, response, method: Method = "residual") -> Decision:
    """Estimate a relative round-trip delay for a validated synthetic input.

    Supply 200 or 500 complex samples per spectrum, at 0.01 GHz increments.
    A report means the selected rule did not reject the single-echo fit.
    """
    if not isinstance(method, str) or method not in ("ratio", "residual"):
        return Decision("invalid_input")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            vectors = _validate(f_ghz, reference, response)
            return _decide(method, *_fit(*vectors))
    except (TypeError, ValueError, ArithmeticError, IndexError):
        return Decision("invalid_input")
