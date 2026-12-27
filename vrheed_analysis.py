"""
VRHEED analysis core.

Pure numpy/scipy — no Qt, no OpenCV, no PySpin — so every routine here can be
unit-tested on any machine without a camera or a display.  ``main.py`` is the
only place that knows about hardware and widgets.

Contents
--------
Electron optics      wavelength_A, ewald_radius
Time series          resample_uniform, decimate_uniform, compute_spectrum,
                     compute_growth_rate, oscillation_stats, damped_sine_fit
MME shutter cycles   smooth_derivative, hinge_fit, mme_cycles
Ga desorption        GA_DESORB_PRESETS, arrhenius_rate, arrhenius_temp_C,
                     arrhenius_temp_with_err, calibrate_arrhenius_ref,
                     ga_desorption_pulses
Profiles / spots     profile_metrics, gaussian_fit, find_streaks, roi_metrics
Lattice metrology    spacing_to_lattice, calibration_constant,
                     lattice_from_calibration, strain_percent
Kinematic simulation reciprocal_basis, simulate_pattern
"""

import numpy as np

try:
    from scipy.signal import detrend, windows, find_peaks, savgol_filter
    from scipy.optimize import curve_fit
    _HAVE_SCIPY = True
except Exception:                                     # pragma: no cover
    _HAVE_SCIPY = False


# ---------------------------------------------------------------------------
# Electron optics
# ---------------------------------------------------------------------------

def wavelength_A(energy_eV):
    """Relativistic de Broglie wavelength of an electron, in angstroms.

    lambda = h / sqrt(2 m e V (1 + eV / 2 m c^2))
           = 12.2639 / sqrt(V + 0.97845e-6 V^2)   [A, V in volts]

    20 keV -> 0.0859 A, which is the number quoted on every RHEED datasheet.
    """
    v = float(energy_eV)
    if v <= 0:
        raise ValueError("energy must be positive")
    return 12.2639 / np.sqrt(v + 0.97845e-6 * v * v)


def ewald_radius(energy_eV):
    """|k| = 2*pi/lambda, in inverse angstroms."""
    return 2.0 * np.pi / wavelength_A(energy_eV)


# ---------------------------------------------------------------------------
# Time series
# ---------------------------------------------------------------------------

def resample_uniform(times, values):
    """Interpolate an unevenly sampled trace onto a uniform grid.

    Frame arrival is never perfectly periodic (USB/GigE jitter, dropped
    frames, binning changes), and an FFT that assumes uniform spacing on
    jittered data smears the oscillation peak.  Resampling at the *median*
    frame interval is robust to a handful of dropped frames.

    Returns ``(t_uniform, v_uniform, fs)`` or ``None`` if there is not enough
    usable data.
    """
    t = np.asarray(times, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if t.size < 8 or t.size != v.size:
        return None
    diffs = np.diff(t)
    if np.any(diffs < 0):
        order = np.argsort(t)
        t, v = t[order], v[order]
        diffs = np.diff(t)
    dt = float(np.median(diffs))
    if not np.isfinite(dt) or dt <= 0:
        return None
    span = t[-1] - t[0]
    n = int(span / dt) + 1
    if n < 8:
        return None
    # Guard against a pathological median (e.g. a long pause) blowing memory.
    n = min(n, 4_000_000)
    tu = t[0] + np.arange(n) * dt
    return tu, np.interp(tu, t, v), 1.0 / dt


def decimate_uniform(t, v, fs, fmax, max_points=4000, oversample=8.0):
    """Block-average a uniformly sampled trace down to ~``max_points``.

    A 30 min growth at 30 fps is 54,000 samples, and a six-parameter
    least-squares fit on that many points stalls the GUI thread.  Averaging
    adjacent samples in blocks keeps every oscillation slower than ``fmax``
    intact provided the decimated rate stays at least ``oversample`` times
    ``fmax`` (8 points per period is ample for a sine fit or a peak finder),
    and it lowers the white-noise level by sqrt(block) as a side effect.  If
    that rate limit cannot be met at ``max_points`` the trace is decimated
    only as far as the limit allows, so the band is never aliased.

    Block averaging is a boxcar filter whose gain at frequency f is close to
    sinc(f / fs_dec); at f = fs_dec / 8 that is 0.974.  Frequency and decay
    are unaffected, and :func:`damped_sine_fit` undoes the amplitude loss.

    Returns ``(t_dec, v_dec, fs_dec)``; the inputs unchanged when no
    decimation is needed or possible.
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    if n <= int(max_points) or fs <= 0:
        return t, v, fs
    block = n // int(max_points)
    fs_floor = float(oversample) * max(float(fmax), 1e-9)
    block = min(block, int(fs / fs_floor))
    if block < 2:
        return t, v, fs
    m = (n // block) * block
    td = t[:m].reshape(-1, block).mean(axis=1)
    vd = v[:m].reshape(-1, block).mean(axis=1)
    return td, vd, fs / block


def compute_spectrum(values, times=None, fps=None):
    """Hann-windowed magnitude spectrum of a detrended trace.

    Returns ``(freq, mag, fs)``; ``(None, None, None)`` when the trace is too
    short.  Either ``times`` (preferred, real timestamps in seconds) or
    ``fps`` must be supplied.
    """
    if times is not None:
        r = resample_uniform(times, values)
        if r is None:
            return None, None, None
        _, data, fs = r
    else:
        data = np.asarray(values, dtype=np.float64)
        fs = float(fps or 0.0)
        if fs <= 0:
            return None, None, None

    n = data.size
    if n < 16 or not np.all(np.isfinite(data)):
        return None, None, None

    data = detrend(data) if _HAVE_SCIPY else data - np.linspace(
        data[0], data[-1], n)
    win = windows.hann(n) if _HAVE_SCIPY else np.hanning(n)
    spec = np.abs(np.fft.rfft(data * win))
    freq = np.fft.rfftfreq(n, d=1.0 / fs)
    return freq, spec, fs


def _refine_peak(freq, mag, i):
    """Sub-bin peak location by parabolic interpolation on log magnitude.

    FFT bin spacing is 1/T; for a 60 s window that is 17 mHz, which is a 2 %
    error on a 1 Hz oscillation.  A three-point parabola through the log of
    the magnitude recovers roughly an order of magnitude of that.
    """
    if i <= 0 or i >= len(mag) - 1:
        return float(freq[i])
    y0, y1, y2 = (np.log(max(float(mag[j]), 1e-30)) for j in (i - 1, i, i + 1))
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-30:
        return float(freq[i])
    delta = 0.5 * (y0 - y2) / denom
    delta = float(np.clip(delta, -0.5, 0.5))
    return float(freq[i] + delta * (freq[1] - freq[0]))


def compute_growth_rate(values, times=None, fps=None, fmin=0.01, fmax=2.0):
    """Dominant oscillation frequency inside ``[fmin, fmax]``.

    Returns ``(freq_hz, mag, freq_axis)``.  ``freq_hz`` is 0.0 when nothing
    usable was found; ``mag``/``freq_axis`` are None when the trace was too
    short to transform at all.
    """
    freq, mag, _ = compute_spectrum(values, times=times, fps=fps)
    if freq is None:
        return 0.0, None, None
    band = (freq >= float(fmin)) & (freq <= float(fmax))
    if not np.any(band):
        return 0.0, mag, freq
    masked = np.where(band, mag, 0.0)
    i = int(np.argmax(masked))
    if masked[i] <= 0:
        return 0.0, mag, freq
    return _refine_peak(freq, mag, i), mag, freq


def oscillation_stats(times, values, fmin=0.01, fmax=2.0):
    """Count RHEED oscillations directly in the time domain.

    An FFT needs several periods before its peak means anything; early in a
    growth you often have two or three oscillations and want the period
    anyway.  Peak-to-peak timing also exposes *chirp* (period drifting as the
    surface roughens) that a single FFT peak averages away, and the decay of
    the peak heights is the damping the growth-mode discussion actually turns
    on.

    Returns a dict with ``n_peaks``, ``period_s``, ``period_std_s``,
    ``rate_hz``, ``damping`` (fractional amplitude loss per period, 0 = none)
    and ``peak_times``; empty dict when fewer than two peaks are found.
    """
    r = resample_uniform(times, values)
    if r is None or not _HAVE_SCIPY:
        return {}
    tu, vu, fs = r
    # Long selections are block-averaged; nothing slower than fmax is lost.
    tu, vu, fs = decimate_uniform(tu, vu, fs, fmax)

    vu = detrend(vu)
    span = float(vu.max() - vu.min())
    if span <= 0:
        return {}
    # A real oscillation cannot be faster than fmax; use that as the minimum
    # peak separation so noise spikes are not counted as periods.
    min_dist = max(1, int(fs / max(float(fmax), 1e-6) * 0.5))
    idx, props = find_peaks(vu, distance=min_dist, prominence=span * 0.10)
    if idx.size < 2:
        return {}

    # Sub-sample peak times from a parabola through each maximum; this keeps
    # the period resolution well below one (possibly decimated) sample.
    pt = tu[idx].copy()
    inner = (idx > 0) & (idx < vu.size - 1)
    if np.any(inner):
        j = idx[inner]
        y0, y1, y2 = vu[j - 1], vu[j], vu[j + 1]
        den = y0 - 2.0 * y1 + y2
        shift = np.where(np.abs(den) > 1e-12,
                         0.5 * (y0 - y2) / np.where(den == 0, 1.0, den), 0.0)
        pt[inner] += np.clip(shift, -0.5, 0.5) / fs
    periods = np.diff(pt)
    if periods.size == 0:
        return {}
    mean_p = float(np.mean(periods))
    if mean_p <= 0 or not (1.0 / max(mean_p, 1e-9) >= float(fmin)):
        return {}

    heights = props['prominences']
    damping = 0.0
    if heights.size >= 2 and heights[0] > 0:
        # Fit ln(amplitude) vs peak index -> fractional loss per period.
        k = np.arange(heights.size, dtype=float)
        slope = np.polyfit(k, np.log(np.maximum(heights, 1e-30)), 1)[0]
        damping = float(1.0 - np.exp(slope))

    return {
        'n_peaks':       int(idx.size),
        'period_s':      mean_p,
        'period_std_s':  float(np.std(periods)),
        'rate_hz':       1.0 / mean_p,
        'damping':       damping,
        'peak_times':    pt,
    }


def _damped_sine(t, amp, f, phi, tau, off, slope):
    return off + slope * t + amp * np.exp(-t / tau) * np.sin(2 * np.pi * f * t + phi)


def damped_sine_fit(times, values, f0=None, fmin=0.01, fmax=2.0):
    """Fit a damped sine plus linear baseline to a RHEED oscillation.

    A third growth-rate method, independent of both the FFT and peak counting.
    Unlike them it returns a genuine *uncertainty* on the rate, from the
    covariance of the fit, and a decay constant that is a cleaner measure of
    roughening than regressing the peak heights.

    Returns a dict with ``rate_hz``, ``rate_err_hz``, ``amplitude``,
    ``tau_s`` (1/e decay), ``n_periods`` and ``r2``; empty dict on failure.
    """
    r = resample_uniform(times, values)
    if r is None or not _HAVE_SCIPY:
        return {}
    tu, vu, fs0 = r
    tu = tu - tu[0]
    span = float(vu.max() - vu.min())
    duration = float(tu[-1])
    if span <= 0 or duration <= 0:
        return {}

    if f0 is None or not (fmin <= f0 <= fmax):
        f0 = compute_growth_rate(vu, times=tu, fmin=fmin, fmax=fmax)[0]
    if f0 <= 0:
        return {}
    # Fewer than ~1.5 periods cannot constrain frequency and decay together.
    if f0 * duration < 1.5:
        return {}

    # The FFT has already located the oscillation, so the fit only needs to
    # resolve the neighbourhood of f0.  Decimating while preserving up to
    # 2*f0 keeps the second harmonic of a cuspy RHEED oscillation and cuts a
    # 54k-point fit to a few thousand points.  The upper frequency bound is
    # clamped to the decimated Nyquist so the fit cannot chase an alias.
    tu, vu, fs = decimate_uniform(tu, vu, fs0, min(float(fmax), 2.0 * f0))
    f_hi = min(float(fmax), 0.5 * fs)
    if not (fmin < f0 < f_hi):
        return {}

    # Phase seed from the projection of the detrended trace onto exp(-i w t):
    # for amp*exp(-t/tau)*sin(w t + phi) that sum is ~ (amp/2i) e^{i phi}
    # times a positive real, so phi = arg(sum) + pi/2.  Starting at the right
    # phase keeps the bounded solver from settling on a half-period slip.
    resid0 = detrend(vu)
    z = np.sum(resid0 * np.exp(-2j * np.pi * f0 * tu))
    phi0 = float(np.angle(z) + 0.5 * np.pi) if abs(z) > 0 else 0.0
    phi0 = float((phi0 + np.pi) % (2 * np.pi) - np.pi)

    p0 = [span / 2.0, f0, phi0, max(duration, 1e-3), float(np.mean(vu)), 0.0]
    try:
        p, cov = curve_fit(
            _damped_sine, tu, vu, p0=p0, maxfev=8000,
            bounds=([0.0, fmin, -2 * np.pi, 1e-3, -np.inf, -np.inf],
                    [np.inf, f_hi, 2 * np.pi, 1e6, np.inf, np.inf]))
    except Exception:
        return {}

    amp, f, _phi, tau, _off, _slope = (float(v) for v in p)
    # Undo the gain of averaging ``block`` point samples at the fitted
    # frequency: sin(pi f block / fs0) / (block sin(pi f / fs0)), which is
    # exactly 1 when nothing was decimated (block = 1).
    block = int(round(fs0 / fs))
    if block > 1:
        x = np.pi * f / fs0
        amp /= max(float(np.sin(block * x) / (block * np.sin(x))), 1e-3)
    err = (float(np.sqrt(abs(cov[1][1]))) if np.all(np.isfinite(cov))
           else float('nan'))
    resid = vu - _damped_sine(tu, *p)
    ss_tot = float(np.sum((vu - vu.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    return {'rate_hz': f, 'rate_err_hz': err, 'amplitude': amp,
            'tau_s': tau, 'n_periods': f * duration, 'r2': r2}


# ---------------------------------------------------------------------------
# Metal-modulated epitaxy (MME) shutter-cycle transients
# ---------------------------------------------------------------------------
#
# In MME the metal shutter is cycled while the nitrogen plasma stays on.  The
# specular intensity in each cycle follows a fixed pattern (Doolittle group,
# ACS Appl. Mater. Interfaces 2020, 12, 37693, Fig. 3):
#
#   A  shutter opens; intensity rises briefly to B as Ga displaces the N adlayer
#   B->F  decay as the wetting bilayer and then droplets form
#   F  shutter closes; the trough ends and the intensity starts to recover
#   F->G  excess Ga is consumed by the nitrogen ("consumption time")
#   G  all excess Ga consumed; the intensity reaches its plateau
#   G->A' dead time, no growth
#
# Growth time is A->G, and III/V = (G - A) / (F - A).  If no Ga desorbs, that
# is the Ga / active-N flux ratio while the shutter is open (Ga mass balance:
# J_Ga t_open = J_N t_growth).
#
# Every time below comes from a continuous two-segment ("hinge") least-squares
# fit to the RAW resampled trace, over a window chosen from the smoothed one.
# Smoothing is used only to find the windows, never to time the points, so a
# longer smoothing window costs no timing bias.  A point that cannot be timed
# against a real plateau or trough is reported as NaN, never guessed.

def smooth_derivative(times, values, window_s=0.3, polyorder=2, _resampled=None):
    """Savitzky-Golay smoothed trace and its time derivative.

    The filter is centred, so it adds no phase lag.  The window is the odd
    sample count nearest ``window_s`` and never shorter than polyorder + 2,
    so at low frame rates the effective window can be longer than asked;
    it is returned so the caller can say so.

    Returns ``(t_uniform, smooth, dI_dt, fs, window_s_effective)`` or None.
    """
    if not _HAVE_SCIPY:
        return None
    r = _resampled if _resampled is not None else resample_uniform(times, values)
    if r is None:
        return None
    tu, vu, fs = r
    w = max(int(round(float(window_s) * fs)), polyorder + 2)
    if w % 2 == 0:
        w += 1
    if w > vu.size:
        return None
    s = savgol_filter(vu, w, polyorder)
    d = savgol_filter(vu, w, polyorder, deriv=1, delta=1.0 / fs)
    return tu, s, d, fs, w / fs


def hinge_fit(t, y, min_pts=3):
    """Continuous two-segment straight-line fit with a free breakpoint.

    Every sample is tried as the breakpoint, using prefix sums so the whole
    search is O(n); the best one is refined to sub-sample precision with a
    parabola through the residual sum of squares, whose curvature also gives
    the 1-sigma uncertainty of the breakpoint.

    Returns a dict ``{'t', 't_err', 'slope_left', 'slope_right', 'level'}``
    (``level`` is the fitted value at the breakpoint) or None.
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = t.size
    if n < 2 * min_pts + 1 or n != y.size:
        return None
    t0 = float(t[0])
    tt = t - t0
    # Centre y: the SSE below is sum(y^2) - beta.rhs, which cancels
    # catastrophically on a large constant offset.
    y_mean = float(np.mean(y))
    y = y - y_mean
    z = np.zeros(1)
    c1 = np.concatenate([z, np.cumsum(tt)])
    c2 = np.concatenate([z, np.cumsum(tt * tt)])
    cy = np.concatenate([z, np.cumsum(y)])
    cty = np.concatenate([z, np.cumsum(tt * y)])
    k = np.arange(min_pts, n - min_pts + 1)        # left = [0, k), right = [k, n)
    tb = tt[k]
    nl = k.astype(np.float64)
    nr = n - nl
    sl_t, sl_t2, sl_y, sl_ty = c1[k], c2[k], cy[k], cty[k]
    sr_t, sr_t2 = c1[n] - sl_t, c2[n] - sl_t2
    sr_y, sr_ty = cy[n] - sl_y, cty[n] - sl_ty
    lu = sl_t - nl * tb
    lu2 = sl_t2 - 2 * tb * sl_t + nl * tb ** 2
    luy = sl_ty - tb * sl_y
    ru = sr_t - nr * tb
    ru2 = sr_t2 - 2 * tb * sr_t + nr * tb ** 2
    ruy = sr_ty - tb * sr_y
    # Model y = a + b*min(t-tb, 0) + c*max(t-tb, 0); normal equations per tb.
    m = np.zeros((k.size, 3, 3))
    m[:, 0, 0] = n
    m[:, 0, 1] = m[:, 1, 0] = lu
    m[:, 0, 2] = m[:, 2, 0] = ru
    m[:, 1, 1] = lu2
    m[:, 2, 2] = ru2
    rhs = np.stack([np.full(k.size, cy[n]), luy, ruy], axis=1)
    det = np.linalg.det(m)
    ok = np.abs(det) > 1e-12 * max(float(np.max(np.abs(det))), 1e-300)
    if not np.any(ok):
        return None
    beta = np.zeros_like(rhs)
    beta[ok] = np.linalg.solve(m[ok], rhs[ok][..., None])[..., 0]
    sse = np.where(ok, float(np.sum(y * y)) - np.sum(beta * rhs, axis=1), np.inf)
    j = int(np.argmin(sse))
    tbest = float(tb[j])
    err = float('nan')
    if 0 < j < sse.size - 1 and np.all(np.isfinite(sse[j - 1:j + 2])):
        h = float(tb[j + 1] - tb[j])
        den = float(sse[j - 1] - 2.0 * sse[j] + sse[j + 1])
        if den > 0 and h > 0:
            tbest += float(np.clip(0.5 * (sse[j - 1] - sse[j + 1]) / den,
                                   -0.5, 0.5)) * h
            sigma2 = max(float(sse[j]), 0.0) / max(n - 4, 1)
            curv = den / (h * h)                  # d2(SSE)/dt2
            err = float(np.sqrt(2.0 * sigma2 / curv)) if curv > 0 else err
    if not err > 0:
        err = float('nan')                # a zero error is not a measurement
    return {'t': tbest + t0, 't_err': err,
            'slope_left': float(beta[j, 1]), 'slope_right': float(beta[j, 2]),
            'level': float(beta[j, 0]) + y_mean}


def kink_fit(t, y, min_pts=3, quad_right=True):
    """Continuous fit of two parabolas joined at a free breakpoint.

    Like hinge_fit, but each side may curve, so the breakpoint is set only
    by the jump in SLOPE, not pulled toward whichever side bends more.  Used
    for F, where a slow decay meets a slow, accelerating recovery.

    quad_right=False keeps the right side straight (4 parameters), for a
    short, steep recovery that a parabola could bend through the kink.

    Returns the same dict as hinge_fit (slopes are the one-sided slopes at
    the breakpoint) plus ``rms`` and ``sse``, or None.
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = t.size
    if n < 2 * min_pts + 1 or n != y.size:
        return None
    tt = t - float(t[0])
    y_mean = float(np.mean(y))
    yc = y - y_mean
    scale = float(tt[-1]) or 1.0
    ks = np.arange(min_pts, n - min_pts + 1)
    npar = 5 if quad_right else 4
    # Prefix sums of x^q and x^q y (x = time scaled to [0, 1]): for a
    # breakpoint at sample k, the left/right sums of (x - xk)^p follow by the
    # binomial theorem, so every candidate costs O(1) and the fit O(n).
    x = tt / scale
    z = np.zeros(1)
    P = [np.concatenate([z, np.cumsum(x ** q)]) for q in range(5)]
    Q = [np.concatenate([z, np.cumsum(x ** q * yc)]) for q in range(3)]
    xb = x[ks]
    binom = ((1,), (1, 1), (1, 2, 1), (1, 3, 3, 1), (1, 4, 6, 4, 1))

    def moments(S, lo, hi, pmax):
        """sum over [lo, hi) of (x - xb)^p * (weight in S), p = 0..pmax."""
        out = []
        for pw in range(pmax + 1):
            acc = np.zeros(ks.size)
            for q in range(pw + 1):
                acc += binom[pw][q] * (-xb) ** (pw - q) * (S[q][hi] - S[q][lo])
            out.append(acc)
        return out

    L = moments(P, 0, ks, 4)                 # left: samples < k
    R = moments(P, ks, n, 4)                 # right: samples >= k
    Ly = moments(Q, 0, ks, 2)
    Ry = moments(Q, ks, n, 2)
    m = np.zeros((ks.size, 5, 5))
    m[:, 0, 0] = n
    m[:, 0, 1] = m[:, 1, 0] = L[1]
    m[:, 0, 2] = m[:, 2, 0] = L[2]
    m[:, 1, 1] = L[2]
    m[:, 1, 2] = m[:, 2, 1] = L[3]
    m[:, 2, 2] = L[4]
    m[:, 0, 3] = m[:, 3, 0] = R[1]
    m[:, 3, 3] = R[2]
    m[:, 0, 4] = m[:, 4, 0] = R[2]
    m[:, 3, 4] = m[:, 4, 3] = R[3]
    m[:, 4, 4] = R[4]
    rhs = np.stack([np.full(ks.size, Q[0][n]), Ly[1], Ly[2], Ry[1], Ry[2]], axis=1)
    m, rhs = m[:, :npar, :npar], rhs[:, :npar]
    det = np.linalg.det(m)
    ok = np.abs(det) > 1e-14 * max(float(np.max(np.abs(det))), 1e-300)
    sse = np.full(ks.size, np.inf)
    beta = np.zeros((ks.size, 5))
    if np.any(ok):
        b = np.linalg.solve(m[ok], rhs[ok][..., None])[..., 0]
        beta[ok, :npar] = b
        sse[ok] = np.maximum(float(np.sum(yc * yc)) - np.sum(b * rhs[ok], axis=1), 0.0)
    if not np.any(np.isfinite(sse)):
        return None
    j = int(np.argmin(sse))
    tbest = float(tt[ks[j]])
    err = float('nan')
    if 0 < j < sse.size - 1 and np.all(np.isfinite(sse[j - 1:j + 2])):
        h = float(tt[ks[j + 1]] - tt[ks[j]])
        den = float(sse[j - 1] - 2.0 * sse[j] + sse[j + 1])
        if den > 0 and h > 0:
            tbest += float(np.clip(0.5 * (sse[j - 1] - sse[j + 1]) / den,
                                   -0.5, 0.5)) * h
            sigma2 = max(float(sse[j]), 0.0) / max(n - npar - 1, 1)
            err = float(np.sqrt(2.0 * sigma2 / (den / (h * h))))
            # A weak kink in noise can have a second, distant SSE minimum
            # that the local curvature knows nothing about.  Widen the error
            # to every breakpoint within one sigma^2 of the best one.
            near = np.isfinite(sse) & (sse <= sse[j] + sigma2)
            if np.any(near):
                err = max(err, float(np.max(np.abs(tt[ks[near]] - tbest))))
    if not err > 0:
        err = float('nan')
    return {'t': tbest + float(t[0]), 't_err': err,
            'slope_left': float(beta[j, 1]) / scale,
            'slope_right': float(beta[j, 3]) / scale,
            'level': float(beta[j, 0]) + y_mean,
            'rms': float(np.sqrt(max(float(sse[j]), 0.0) / max(n - npar, 1))),
            'sse': float(sse[j]), 'npar': npar + 1}


def _kink_best(t, y):
    """kink_fit with a straight or a parabolic right side, chosen by BIC.

    Only fits whose slope jumps UP at the breakpoint count when there is
    one: over a short right side a parabola can bend through the kink and
    fit better with a nonsense breakpoint on the floor.
    """
    fits = [h for h in (kink_fit(t, y, quad_right=True),
                        kink_fit(t, y, quad_right=False)) if h is not None]
    up = [h for h in fits if h['slope_right'] > h['slope_left']]
    fits = up or fits
    if not fits:
        return None
    n = len(t)
    return min(fits, key=lambda h: n * np.log(max(h['sse'], 1e-300) / n)
               + h['npar'] * np.log(n))


def _first_index(mask, start, stop, step=1):
    """First index i in range(start, stop, step) with mask[i], else None."""
    for i in range(start, stop, step):
        if mask[i]:
            return i
    return None


F_FRAC = 0.07       # trough-window level, fraction of the swing above I_F
MAX_REL_ERR = 0.05  # a cycle whose III/V is less certain than this is rejected
G_START = 0.50      # G window starts where the recovery is this far below the plateau
KNEE_RATIO = 0.35   # G: post-knee slope must be below this x pre-knee slope


def mme_cycles(times, values, smooth_s=0.3, open_s=None, flat_frac=0.10,
               window_frac=0.30, flux_n_mls=None, flux_des_mls=None,
               flux_al_mls=None, open_al_s=None, flux_ga_mls=None):
    """Locate A, B, F, G in every complete MME shutter cycle of a trace.

    Parameters
    ----------
    smooth_s     Savitzky-Golay window used to find the cycles and plateaus.
                 It does not set the timing precision (see module notes).
    open_s       Group-III (Ga or Al) shutter open time from the recipe.  When
                 given, only the sharper shutter edge (A or F) comes from the
                 data and the other is that edge +/- open_s; a detected other
                 edge that disagrees flags the cycle.  None/0 detects both.
    flat_frac    A sample is "flat" (plateau) when |dI/dt| is below this
                 fraction of the cycle's steepest descent.
    window_frac  Fraction of the plateau-to-trough swing that bounds each
                 hinge-fit window around a point.
    flux_n_mls   Optional active-N incorporation flux (ML/s).  Together with
                 ``flux_des_mls``, corrects the apparent RHEED time ratio
                 (G - A) / (F - A) for thermal group-III (Ga or Al) desorption:
                 III/V_true = (1 + Phi_des / Phi_N) * (G - A) / (F - A).
    flux_des_mls Optional group-III thermal desorption rate (ML/s) at T_sub.
    flux_al_mls  Optional incident Al flux (ML/s) for ternary AlGaN MME;
                 computes cycle-averaged AlN mole fraction x_Al = Phi_Al * t_Al
                 / (Phi_N * (G - A)) when Ga is also supplied.
    open_al_s    Optional separate Al shutter open time (s) for asynchronous
                 AlGaN MME; defaults to the cycle's III open time ``t_open``.
    flux_ga_mls  Optional incident Ga flux (ML/s); when explicitly 0 with
                 ``flux_al_mls > 0`` (binary AlN MME), ternary ``x_al`` is
                 omitted so excess Al desorption cannot report x_Al > 1.

    Returns a dict, or {} when the trace is too short or has no cycle:

    ``cycles``  list of dicts with A, B, F, G (s), A_err, F_err, G_err (1-sigma
                from the fits), P (plateau level), I_F (trough level),
                t_open, t_cons, t_growth, t_dead (to the next A, NaN for the
                last), ratio, ratio_err, and ``note`` ('' when fully resolved;
                otherwise why a value is NaN).
    ``n``, ``n_rejected``, ``ratio_mean``, ``ratio_std``, ``t_open_mean``,
    ``t_cons_mean``, ``t_dead_mean``, ``smooth_s`` (effective), ``open_s``,
    ``method`` ('recipe' or 'detected').
    """
    if not _HAVE_SCIPY:
        return {}
    r = resample_uniform(times, values)
    sd = smooth_derivative(times, values, smooth_s, _resampled=r) if r is not None else None
    if r is None or sd is None:
        return {}
    tu, vu, fs = r
    _, s, d, _, w_eff = sd
    n = s.size
    w = max(int(round(w_eff * fs)), 3)
    lo5, hi95 = np.percentile(s, [5, 95])
    span = float(hi95 - lo5)
    if span <= 0:
        return {}
    open_s = float(open_s) if open_s else None
    min_plateau = max(5, w)

    # Troughs: the prominence is relative to the 5-95 % span, so one glitch
    # cannot set the scale, and the small wetting-layer undulations inside a
    # decay are far below it.
    troughs, _ = find_peaks(-s, prominence=0.25 * span, distance=max(1, 2 * w))
    if troughs.size == 0:
        return {}
    K = troughs.size

    # Steepest descent of each cycle (between the previous trough and this
    # one) scales the flatness test.  The recovery is located by LEVEL -- the
    # first point after the trough back above the midpoint -- not by the
    # steepest positive slope, because the short A->B rise of the next
    # opening is usually much steeper than the whole consumption recovery.
    steep = np.empty(K)
    rise_i = np.empty(K, dtype=int)
    for k in range(K):
        lo = troughs[k - 1] if k else 0
        seg = d[lo:troughs[k]]
        steep[k] = abs(float(seg.min())) if seg.size and seg.min() < 0 else np.nan
        hi = troughs[k + 1] if k + 1 < K else n
        mid = 0.5 * (float(s[troughs[k]:hi].max()) + float(s[troughs[k]]))
        j = _first_index(s >= mid, troughs[k], hi)
        rise_i[k] = j if j is not None else hi - 1

    resid = vu - s
    noise = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    noise_s = noise / np.sqrt(w)          # residual noise of the smoothed trace
    s_light = savgol_filter(vu, 5, 2) if n >= 5 else vu
    noise_light = noise / np.sqrt(2.0)
    # White-noise gain of the Savitzky-Golay first derivative (polyorder 2
    # and 1 share it): sigma / (dt * sqrt(sum i^2)), sum i^2 = w(w^2-1)/12.
    noise_d = noise * fs / np.sqrt(w * (w * w - 1) / 12.0)

    def plateau(lo, hi, dscale):
        """Median level and flat indices of the upper part of s[lo:hi]."""
        if hi - lo < min_plateau or not np.isfinite(dscale):
            return None, None
        seg = s[lo:hi]
        bottom = float(seg.min())
        mid = 0.5 * (float(seg.max()) + bottom)
        flat = (np.abs(d[lo:hi]) < max(flat_frac * dscale, 3.0 * noise_d)) \
            & (seg > mid)
        if np.count_nonzero(flat) < min_plateau:
            return None, None
        # A slow consumption recovery can be as shallow as the flatness
        # limit, and a long one outnumbers the dead-time samples, so the
        # plateau is the most POPULATED flat level (a histogram mode), not
        # the median of everything flat.  Then refine with the median of the
        # samples near that level.
        vals = seg[flat]
        bw = max(2.0 * noise_s, 0.02 * (float(vals.max()) - bottom), 1e-12)
        nb = int(min(max((float(vals.max()) - float(vals.min())) / bw, 1), 2000)) + 1
        hist, edges = np.histogram(vals, bins=nb)
        jb = int(np.argmax(hist))
        level = 0.5 * float(edges[jb] + edges[jb + 1])
        for _ in range(2):
            tol = max(3.0 * noise_s, 0.08 * (level - bottom))
            on = flat & (np.abs(seg - level) <= tol)
            if np.count_nonzero(on) < min_plateau:
                return None, None
            level = float(np.median(seg[on]))
        return level, np.where(on)[0] + lo

    # Plateau before each cycle's opening: between the previous recovery's
    # steepest point and this trough.
    pre = []
    for k in range(K):
        lo = rise_i[k - 1] if k else 0
        pre.append(plateau(lo, troughs[k], steep[k]))
    # Plateau after the last recovery (before end of data).
    last_post = plateau(rise_i[K - 1], n, steep[K - 1])

    def opening(f, p_k, flat_k, i_f):
        """A (and B) of the opening before trough f: ((A, A_err, B), None)
        or (None, reason)."""
        if p_k is None:
            return None, 'no plateau before opening'
        tol_p = max(3.0 * noise_s, 0.08 * (p_k - i_f))
        before = flat_k[flat_k < f]
        if before.size == 0:
            return None, 'no plateau before opening'
        pl_last = int(before[-1])
        # Departure: the first point after the plateau that falls well
        # below it.  Searching forward from the plateau, not back from the
        # steepest slope, keeps a wetting-layer step from posing as A.
        drop = _first_index(s < p_k - window_frac * (p_k - i_f), pl_last, f + 1)
        if drop is None:
            return None, 'no departure from plateau'
        # Start of this plateau: walk back to the end of the previous
        # recovery, so the fit sees only plateau + opening and cannot
        # latch onto the previous cycle's G knee instead.
        start = pl_last
        while start > 0 and s[start - 1] >= p_k - tol_p:
            start -= 1
        # The A->B rise lasts a fraction of a second, so look for it in a
        # lightly smoothed copy; the main smoothing can flatten it away.
        ib = start + int(np.argmax(s_light[start:drop + 1]))
        bump = float(s_light[ib]) - p_k > max(3.0 * noise_light,
                                              0.02 * (p_k - i_f))
        end = ib if bump else drop
        if min(ib, pl_last) - start < min_plateau:
            return None, 'no plateau before opening'
        # The walk back can reach into the tail of the previous recovery,
        # whose knee (the previous G) then outweighs the opening.  If the
        # fit lands on a rise INTO a flat stretch, that is what happened:
        # start again just after it.
        h = None
        for _ in range(3):
            # min_pts=2: the A->B rise can be only two or three frames.
            cand = hinge_fit(tu[start:end + 1], vu[start:end + 1], min_pts=2)
            if cand is None:
                break
            if abs(cand['slope_left']) <= 0.2 * abs(cand['slope_right']):
                h = cand
                break
            nxt = int(np.searchsorted(tu, cand['t'])) + 1
            if (cand['slope_left'] <= 0 or nxt <= start
                    or min(ib, pl_last) - nxt < min_plateau):
                break
            start = nxt
        if h is None:
            return None, 'opening not resolved (A)'
        A, A_err = h['t'], h['t_err']
        if not np.isfinite(A_err) and bump and tu[ib] - A <= 2.5 / fs:
            # The rise to B took one or two frames: the breakpoint sits
            # at the end of its window and has no SSE curvature, but A is
            # still pinned between two frames.
            A_err = 1.0 / fs
        B = float(tu[ib]) if bump else A
        return (A, A_err, B), None

    cycles, skipped = [], []
    for k in range(K):
        f = troughs[k]
        p_k, flat_k = pre[k]
        p_next, flat_next = pre[k + 1] if k + 1 < K else last_post
        i_f = float(s[f])
        note = []
        A = A_err = B = F = F_err = G = G_err = np.nan

        # ---- F: slope jump between the decay and the recovery ------------
        p_ref = p_k if p_k is not None else p_next
        if p_ref is None:
            skipped.append((float(tu[f]), 'no plateau on either side'))
            continue
        # Window: from where the decay is still window_frac of the swing
        # above the trough (or the end of its fast part, below) to where the
        # recovery is only F_FRAC above it.  The recovery side stays low so
        # the window ends before a steep bilayer rise; the parabolic sides of
        # kink_fit absorb the slow curvature on both sides (E->F sag,
        # droplet-limited start of the recovery).
        a0 = _first_index(s > i_f + window_frac * (p_ref - i_f), f, -1, -1)
        # The recovery's low crossing: walk back from where it is well clear
        # of the noise (window_frac), so a noise blip on the floor cannot end
        # the window before F.
        a1_hi = _first_index(s > i_f + window_frac * (p_ref - i_f), f, n)
        a1 = None
        if a1_hi is not None:
            jl = _first_index(s <= i_f + F_FRAC * (p_ref - i_f), a1_hi, f - 1, -1)
            a1 = (jl + 1) if jl is not None else a1_hi
        if a0 is not None and np.isfinite(steep[k]):
            # ...but no further back than the slow part of the decay: a
            # wetting-layer step (C->D, D->E) is a sharper kink than F.
            # Walk back from the low-level crossing, not from the minimum: on
            # a flat, noisy floor the minimum can sit seconds after F and a
            # noise wiggle next to it would cut F out of the window.
            lo_x = _first_index(s > i_f + F_FRAC * (p_ref - i_f), f, a0 - 1, -1)
            fast = _first_index(d < -max(flat_frac * steep[k], 3.0 * noise_d),
                                lo_x if lo_x is not None else f, a0 - 1, -1)
            # A V-shaped trough (open time of a second or so) decays fast
            # right up to F; then the decay itself is the left side.
            if fast is not None and f - fast > 4 * w:
                a0 = fast + 1
        h = None
        if a0 is not None and a1 is not None:
            # Right edge: the low crossing, unless the recovery is steep from
            # F on and reaches it within a few frames -- too short for the
            # right side to pin a slope.  Then go up to 4 smoothing windows
            # past the trough, but not past the window_frac crossing.
            a1_used = max(a1, min(a1_hi, f + 4 * w))
            if a1_used < n and a1_used - a0 >= 7:
                h = _kink_best(tu[a0:a1_used + 1], vu[a0:a1_used + 1])
            # A long left side of curved decay (an exponential tail) is more
            # than a parabola can follow: it bottoms out before F and turns
            # up, so the fit says the trace was RISING into F, and F comes
            # out late.  Move the start halfway to F and refit while that is
            # so.  (Shortening it further lets the parabola bend through the
            # kink instead.)
            for _ in range(3):
                if h is None or h['slope_left'] <= 0:
                    break
                i_h = int(np.searchsorted(tu, h['t']))
                lo2 = (a0 + i_h) // 2
                if i_h - lo2 < 4 * w or a1_used - lo2 < 7:
                    break
                h2 = _kink_best(tu[lo2:a1_used + 1], vu[lo2:a1_used + 1])
                if h2 is None or not h2['slope_right'] > h2['slope_left']:
                    break
                h, a0 = h2, lo2
            # The slope must jump UP at F.  Just after F it can still be
            # slightly negative: the recovery starts slowly (droplets first).
            if h and h['slope_right'] > h['slope_left']:
                F, F_err = h['t'], h['t_err']
                # The fit's own error assumes the window is right.  In noise
                # a gentle kink moves with the window, so refit on two
                # narrower windows and add the largest shift to the error.
                i_h = int(np.searchsorted(tu, F))
                shift = 0.0
                for lo_v, hi_v in ((a0, i_h + int(0.7 * (a1_used - i_h))),
                                   (a0 + int(0.3 * (i_h - a0)), a1_used)):
                    if hi_v - i_h < 3 or i_h - lo_v < 3:
                        continue
                    hv = _kink_best(tu[lo_v:hi_v + 1], vu[lo_v:hi_v + 1])
                    if hv is not None and hv['slope_right'] > hv['slope_left']:
                        shift = max(shift, abs(hv['t'] - F))
                F_err = float(np.hypot(F_err, shift))

        # ---- A, B: opening, from the plateau before this cycle -------------
        op, why = opening(f, p_k, flat_k, i_f)
        if open_s is None:
            if not np.isfinite(F):
                skipped.append((float(tu[f]), 'trough not resolved (F)'))
                continue
            if op is None:
                skipped.append((float(tu[f]), why))
                continue
            A, A_err, B = op
        else:
            # Recipe open time: one shutter edge from the trace, the other
            # from the recipe.  Use the sharper edge.  In Fig. 3 that is A
            # (the B spike pins it to a frame) while F is a gentle kink; on a
            # flat-topped trace without a spike it is usually F.
            # When both edges are found, their spacing is checked against the
            # recipe once for the whole run, after this loop (rchk).
            a_ok = op is not None and np.isfinite(op[1])
            f_ok = np.isfinite(F) and np.isfinite(F_err)
            rchk = ((F - op[0] - open_s, float(np.hypot(F_err, op[1])))
                    if a_ok and f_ok else None)
            if a_ok and (not f_ok or op[1] < F_err):
                A, A_err, B = op
                if rchk is None:
                    # F not found to compare with: at least A + open time
                    # must land in this cycle's trough.
                    i_c = int(np.searchsorted(tu, A + open_s))
                    if i_c >= n or float(s[i_c]) - i_f > 0.3 * (p_ref - i_f):
                        note.append('recipe open time does not match the trace')
                        A_err = np.nan
                F, F_err = A + open_s, A_err
                A_err = 0.0 if np.isfinite(A_err) else A_err
            elif f_ok:
                A, A_err = F - open_s, 0.0
                if A < tu[0]:
                    skipped.append((float(tu[f]), 'opening before selection'))
                    continue
                ia = int(np.searchsorted(tu, A))
                B = float(tu[ia + int(np.argmax(s[ia:f]))]) if f > ia else A
                if rchk is None and p_k is not None:
                    # No opening found to compare with: at least the surface
                    # must still be on its plateau just before A.  A wrong
                    # open time puts A in the trough or the previous cycle.
                    ip = max(ia - w, 0)
                    if abs(float(s[ip]) - p_k) > max(3.0 * noise_s,
                                                     0.15 * (p_k - i_f)):
                        note.append('recipe open time does not match the trace')
                        A_err = np.nan
            else:
                skipped.append((float(tu[f]), 'trough not resolved (F)'))
                continue

        # ---- G: recovery meets the following plateau -----------------------
        if p_next is None:
            note.append('no plateau after recovery')
        else:
            # Start at half the recovery: above the slow start of a Fig. 3
            # recovery and the fast start of a droplet-limited one, below the
            # shoulder.
            lev_g = p_next - G_START * (p_next - i_f)
            g0 = _first_index(s >= lev_g, f, n)
            later = flat_next[flat_next > (g0 if g0 is not None else n)]
            if g0 is None or later.size < min_plateau:
                note.append('recovery not finished')
            else:
                g1 = int(later[-1])
                h = _last_knee(tu, vu, g0, g1)
                if h and g1 - int(np.searchsorted(tu, h['t'])) >= min_plateau:
                    G, G_err = h['t'], h['t_err']
                else:
                    note.append('no knee into a flat plateau')

        t_open = F - A
        if not (t_open > 0):
            skipped.append((float(tu[f]), 'A not before F'))
            continue
        ratio = (G - A) / t_open if np.isfinite(G) and G > F else np.nan
        ratio_err = np.nan
        if np.isfinite(G) and not G > F:
            note.append('G not after F')
        if np.isfinite(ratio):
            # ratio = (G - A) / (F - A); propagate the 1-sigma fit errors.
            # With the recipe open time, A and F move together (one edge
            # measured, F_err carries its error).
            dg = 1.0 / t_open
            if open_s is not None:
                df, da = -1.0 / t_open, 0.0
            else:
                df = -(G - A) / t_open ** 2
                da = (G - F) / t_open ** 2
            errs = [(dg, G_err), (df, F_err), (da, A_err)]
            if all(np.isfinite(e) for _, e in errs):
                ratio_err = float(np.sqrt(sum((c * e) ** 2 for c, e in errs)))
                if ratio_err > MAX_REL_ERR * ratio:
                    # A weak kink in heavy noise: the fit found a point, but
                    # one the data barely prefers.  Keep it out of the mean.
                    note.append('timing too uncertain (III/V ± %.0f %%)'
                                % (100.0 * ratio_err / ratio))
                    ratio = ratio_err = np.nan
            else:
                # A breakpoint whose residual minimum is at the edge of its
                # window, or has no curvature, is not a measurement.  Seen on
                # open times only a few frames long.
                note.append('point timing not resolved')
                ratio = np.nan
        cycles.append({'k': k, 'A': A, 'A_err': A_err, 'B': B, 'F': F, 'F_err': F_err,
                       'G': G, 'G_err': G_err, 'P': p_ref, 'I_F': i_f,
                       't_open': t_open,
                       't_cons': G - F if np.isfinite(G) else np.nan,
                       't_growth': G - A if np.isfinite(G) else np.nan,
                       't_dead': np.nan, 'ratio': ratio, 'ratio_err': ratio_err,
                       'note': '; '.join(note),
                       '_rchk': rchk if open_s is not None else None})

    recipe_offset = np.nan
    if open_s is not None:
        # Check the recipe against the trace once, over every cycle where
        # both shutter edges were found: the same open time applies to all
        # of them, and a single cycle's F can be too uncertain to refute
        # anything.  Detected F runs ~0.1 s early on a Fig. 3 trace, so a
        # mismatch is only an error beyond min(0.25 s, 4 % of the open
        # time); a smaller one is carried into every III/V error.
        ck = np.array([c['_rchk'] for c in cycles if c['_rchk'] is not None])
        if not ck.size:
            for c in cycles:
                c['note'] = '; '.join(x for x in (
                    c['note'], 'recipe not verified against the trace') if x)
        if ck.size:
            d, e = ck[:, 0], ck[:, 1]
            recipe_offset = float(np.median(d))
            se = float(np.median(e)) / np.sqrt(d.size)
            if d.size >= 3:
                se = max(se, 1.2533 * 1.4826
                         * float(np.median(np.abs(d - recipe_offset)))
                         / np.sqrt(d.size))
            tol = max(3.0 * se, 2.0 / fs, min(0.25, 0.04 * open_s))
            for c in cycles:
                if abs(recipe_offset) > tol:
                    c['note'] = '; '.join(x for x in (
                        c['note'], 'recipe open time does not match the trace'
                        ' (measured %.2f s)' % (open_s + recipe_offset)) if x)
                    c['ratio'] = c['ratio_err'] = np.nan
                elif np.isfinite(c['ratio']):
                    c['ratio_err'] = float(np.hypot(
                        c['ratio_err'], c['ratio'] * recipe_offset / open_s))
                    if c['ratio_err'] > MAX_REL_ERR * c['ratio']:
                        c['note'] = '; '.join(x for x in (
                            c['note'], 'timing too uncertain (III/V ± %.0f %%)'
                            % (100.0 * c['ratio_err'] / c['ratio'])) if x)
                        c['ratio'] = c['ratio_err'] = np.nan
    for c in cycles:
        c.pop('_rchk', None)

    if open_s is None:
        # The shutter open time is the recipe's and the same every cycle, so
        # a cycle whose detected open time stands out from the others has a
        # misplaced A or F -- typically a gentle F kink lost in noise, whose
        # fit error does not know it.  Keep it out of the mean.
        ok = [c for c in cycles if np.isfinite(c['ratio'])]
        if len(ok) >= 4:
            to = np.array([c['t_open'] for c in ok])
            med = float(np.median(to))
            rsd = 1.4826 * float(np.median(np.abs(to - med)))
            for c in ok:
                own = float(np.hypot(c['F_err'], c['A_err']))
                lim = max(4.0 * rsd, 3.0 * own, 2.0 / fs)
                if abs(c['t_open'] - med) > lim:
                    c['note'] = '; '.join(x for x in (
                        c['note'], 'open time %.2f s, others %.2f s'
                        % (c['t_open'], med)) if x)
                    c['ratio'] = c['ratio_err'] = np.nan

    for a, b in zip(cycles, cycles[1:]):
        # Only between consecutive shutter cycles; a skipped one in between
        # would make this a period, not a dead time.
        if b['k'] == a['k'] + 1 and np.isfinite(a['G']) and b['A'] > a['G']:
            a['t_dead'] = b['A'] - a['G']

    # Optional Ga-desorption correction and AlGaN composition mass balance:
    #   Phi_Ga * t_open + Phi_Al * t_Al = (Phi_N + Phi_des) * (G - A)
    #   => III/N_true = (1 + Phi_des / Phi_N) * (G - A) / (F - A).
    fn_val = (float(flux_n_mls)
              if flux_n_mls is not None and float(flux_n_mls) > 0.0 else None)
    fd_val = (float(flux_des_mls)
              if flux_des_mls is not None and float(flux_des_mls) >= 0.0
              else None)
    fal_val = (float(flux_al_mls)
               if flux_al_mls is not None and float(flux_al_mls) > 0.0
               else None)
    ternary_algan = (flux_ga_mls is None or float(flux_ga_mls) > 0.0)
    oal_val = (float(open_al_s)
               if open_al_s is not None and float(open_al_s) > 0.0 else None)
    des_factor = ((1.0 + fd_val / fn_val)
                  if (fn_val is not None and fd_val is not None) else None)
    des_frac = (fd_val / (fn_val + fd_val)
                if (fn_val is not None and fd_val is not None
                    and (fn_val + fd_val) > 0.0) else float('nan'))
    for c in cycles:
        c['ratio_true'] = (c['ratio'] * des_factor
                           if (des_factor is not None and np.isfinite(c['ratio']))
                           else float('nan'))
        c['ratio_true_err'] = (c['ratio_err'] * des_factor
                               if (des_factor is not None
                                   and np.isfinite(c['ratio'])
                                   and np.isfinite(c['ratio_err']))
                               else float('nan'))
        if (fn_val is not None and fal_val is not None and ternary_algan
                and np.isfinite(c['ratio']) and np.isfinite(c['t_growth'])
                and c['t_growth'] > 0.0):
            t_al_c = oal_val if oal_val is not None else c['t_open']
            c['t_open_al'] = t_al_c
            c['x_al'] = min(1.0, (fal_val * t_al_c) / (fn_val * c['t_growth']))
        else:
            c['t_open_al'] = (oal_val if oal_val is not None
                              else (c['t_open'] if fal_val is not None
                                    else float('nan')))
            c['x_al'] = float('nan')

    if not cycles:
        return {'cycles': [], 'skipped': skipped, 'n': 0,
                'n_rejected': 0} if skipped else {}

    def stat(key, fn):
        v = np.array([c[key] for c in cycles], dtype=np.float64)
        v = v[np.isfinite(v)]
        return float(fn(v)) if v.size else float('nan')

    good = [c for c in cycles if np.isfinite(c['ratio'])]
    return {'cycles': cycles, 'skipped': skipped, 'n': len(good),
            'n_rejected': len(cycles) - len(good),
            'ratio_mean': stat('ratio', np.mean),
            'ratio_std': stat('ratio', np.std) if len(good) > 1 else float('nan'),
            'ratio_true_mean': stat('ratio_true', np.mean),
            'ratio_true_std': (stat('ratio_true', np.std)
                               if len(good) > 1 else float('nan')),
            'x_al_mean': stat('x_al', np.mean),
            'desorbed_frac': des_frac,
            'flux_des_mls': fd_val if fd_val is not None else float('nan'),
            'flux_n_mls': fn_val if fn_val is not None else float('nan'),
            't_open_mean': stat('t_open', np.mean),
            't_cons_mean': stat('t_cons', np.mean),
            't_dead_mean': stat('t_dead', np.mean),
            'smooth_s': w_eff, 'open_s': open_s,
            'recipe_offset_s': recipe_offset,
            'method': 'recipe' if open_s is not None else 'detected'}


def _last_knee(tu, vu, i0, i1, max_iter=4):
    """G: the knee where the steep consumption rise meets the plateau.

    Fit a hinge from the steepest point of the recovery to the end of the
    plateau.  If the segment after the knee is still rising at more than
    KNEE_RATIO of the slope before it, the knee is an intermediate bend of
    the rise, so fit again from there.  A plateau that keeps creeping up
    (Fig. 3 of the MME paper: 0.70 -> 0.77 over the dead time) is well below
    that ratio and does not move G.
    """
    for _ in range(max_iter):
        if i1 - i0 < 7:
            return None
        h = hinge_fit(tu[i0:i1 + 1], vu[i0:i1 + 1])
        if h is None or h['slope_left'] <= 0:
            return None
        if h['slope_right'] < KNEE_RATIO * h['slope_left']:
            return h
        ig = int(np.searchsorted(tu, h['t']))
        if ig <= i0:
            return None
        i0 = ig
    return None


# ---------------------------------------------------------------------------
# Gallium desorption & Arrhenius substrate-temperature thermometry
# ---------------------------------------------------------------------------
#
# In III-nitride PAMBE (GaN/AlGaN/AlN), pulsing Ga in vacuum (active-N shutter
# closed) and timing the specular RHEED recovery is a primary pyrometer-free
# calibration of the true sample surface temperature T_sub (Adelmann et al.,
# J. Appl. Phys. 91, 9638 (2002); Heying et al., J. Appl. Phys. 88, 1855
# (2000); Brown, Koblmuller & Speck, J. Appl. Phys. 99, 074902 (2006)).
#
# Each Ga pulse on a clean surface proceeds through up to four stages:
#
#   A -> C   Ga shutter opens at A; the ~2.4 ML laterally contracted bilayer
#            forms (often with a 1.0 ML adsorption oscillation).
#   C -> F   If Phi_Ga > Phi_des(T), liquid Ga droplets accumulate until the
#            Ga shutter closes at F (t_open = F - A).
#   F -> D   Droplets evaporate in vacuum at constant zeroth-order rate while
#            feeding the bilayer, holding RHEED low until droplets clear at D
#            (t_drop = D - F; D = F when no droplets formed).
#   D -> G   The bilayer itself desorbs (often with a 1.0 ML bioscillation
#            shoulder/dip), returning to the bare-surface plateau at G
#            (t_bilayer = G - D, total post-shutter t_des = G - F).
#
# Three ways to extract Phi_des (and hence T_sub via the Arrhenius law):
#   1. Pulse mass balance (known Phi_Ga):
#          Phi_Ga * t_open = Phi_des * (t_open + t_des)
#          => Phi_des = Phi_Ga * (F - A) / (G - A)
#   2. Stepped-t_open linear fit (2+ pulses with distinct t_open in droplets):
#          dt_des / dt_open = m = Phi_Ga / Phi_des - 1
#          => Phi_des = Phi_Ga / (1 + m)   (cancels the bilayer tail offset)
#   3. Intrinsic bilayer clearing time (no Phi_Ga needed):
#          Phi_des_BL = Theta_BL / (G - D)

KB_EV_PER_K = 8.617333262e-5   # Boltzmann constant (eV / K, CODATA exact)
GAN_ML_A = 2.593               # wurtzite GaN(0001) c/2 monolayer thickness (A)
ALN_ML_A = 2.490               # wurtzite AlN(0001) c/2 monolayer thickness (A)

# Built-in Arrhenius presets anchored at (T_ref, Phi_ref) so chamber-specific
# re-anchoring shifts T_ref or Phi_ref cleanly without 10^14 prefactor typos:
#   Phi_des(T) = rref_mls * exp(-(ea_eV / k_B) * (1/T - 1/T_ref))
#
# 1. Heying et al., J. Appl. Phys. 88, 1855 (2000) — Ga on GaN(0001):
#      F_des = (2.2e15 nm/min) * exp(-2.832 eV / k_B T)
#      At 720 C (993.15 K): 9.3177 nm/min = 0.5989 ML/s (c/2 = 2.593 A).
# 2. Brown, Koblmuller & Speck, J. Appl. Phys. 99, 074902 (2006), 1.0 ML Ga:
#      F_1ML = (4.36e11 ML/s) * exp(-2.430 eV / k_B T)
#      At 720 C: 0.2034 ML/s (3.164 nm/min).
# 3. Brown et al. (2006), 2.4 ML saturated Ga bilayer clearing time (tau_BL =
#    71 s at 681 C with E_a = 2.430 eV => tau_BL = 22.25 s at 720 C => 0.1079 ML/s).
# 4. Elemental liquid Ga Hertz-Knudsen Langmuir evaporation (Alcock et al.
#    1984 vapor pressure divided by GaN(0001) site density 1.136e15 cm^-2):
#      E_a = 2.703 eV, Phi_ref(720 C) = 0.0229 ML/s.
# 5. Cho, Lee, Page, Jena & Xing (Appl. Phys. Express 13, 025502 (2020)) — Al
#    droplet desorption on bulk AlN(0001) (Al polishing & high-T AlN MBE, TC):
#      E_a = 3.810 eV, U_des(1095 C) = 2.83 nm/min = 0.1894 ML/s (c/2 = 2.490 A).
# 6. Elemental liquid Al Hertz-Knudsen Langmuir evaporation (Alcock et al.
#    1984 vapor pressure divided by AlN(0001) site density 1.192e15 cm^-2;
#    matches Koblmueller et al., J. Appl. Phys. 93, 9591 (2003) real T_sub):
#      E_a = 3.103 eV, Phi_ref(850 C) = 0.1575 ML/s.
_HEYING_RREF_MLS = round(
    float((2.2e15 / (GAN_ML_A * 6.0))
          * np.exp(-2.832 / (KB_EV_PER_K * (720.0 + 273.15)))), 6)
_BROWN_1ML_RREF_MLS = round(
    float(4.36e11 * np.exp(-2.430 / (KB_EV_PER_K * (720.0 + 273.15)))), 6)
_BROWN_BL_RREF_MLS = round(
    float((2.40 / 71.0) * np.exp(
        (2.430 / KB_EV_PER_K)
        * (1.0 / (681.0 + 273.15) - 1.0 / (720.0 + 273.15)))), 6)
_CHO_ALN_RREF_MLS = round(float(2.83 / (ALN_ML_A * 6.0)), 6)

GA_DESORB_PRESETS = (
    {'key': 'heying_droplet',
     'label': 'GaN(0001) Ga droplet boundary (Heying/Speck)',
     'ea_eV': 2.832, 'tref_C': 720.0, 'rref_mls': _HEYING_RREF_MLS,
     'theta_ml': 2.40, 'mode': 'flux', 'species': 'Ga'},
    {'key': 'brown_1ml',
     'label': 'GaN(0001) 1.0 ML Ga adlayer (Brown/Speck)',
     'ea_eV': 2.430, 'tref_C': 720.0, 'rref_mls': _BROWN_1ML_RREF_MLS,
     'theta_ml': 1.00, 'mode': 'flux', 'species': 'Ga'},
    {'key': 'brown_bilayer',
     'label': 'GaN(0001) 2.4 ML Ga bilayer time (Brown/Speck)',
     'ea_eV': 2.430, 'tref_C': 720.0, 'rref_mls': _BROWN_BL_RREF_MLS,
     'theta_ml': 2.40, 'mode': 'bilayer', 'species': 'Ga'},
    {'key': 'langmuir_ga',
     'label': 'Liquid Ga Langmuir (Hertz-Knudsen)',
     'ea_eV': 2.703, 'tref_C': 720.0, 'rref_mls': 0.0229,
     'theta_ml': 2.40, 'mode': 'flux', 'species': 'Ga'},
    {'key': 'aln_droplet',
     'label': 'AlN(0001) Al droplet boundary (Cho/Cornell TC)',
     'ea_eV': 3.810, 'tref_C': 1095.0, 'rref_mls': _CHO_ALN_RREF_MLS,
     'theta_ml': 2.00, 'mode': 'flux', 'species': 'Al'},
    {'key': 'langmuir_al',
     'label': 'Liquid Al Langmuir (Hertz-Knudsen, real T)',
     'ea_eV': 3.103, 'tref_C': 850.0, 'rref_mls': 0.1575,
     'theta_ml': 2.00, 'mode': 'flux', 'species': 'Al'},
    {'key': 'custom',
     'label': 'Custom (chamber-calibrated)',
     'ea_eV': None, 'tref_C': None, 'rref_mls': None,
     'theta_ml': None, 'mode': None, 'species': None},
)
GA_DESORB_PRESET_MAP = {p['key']: p for p in GA_DESORB_PRESETS}
III_DESORB_PRESETS = GA_DESORB_PRESETS
III_DESORB_PRESET_MAP = GA_DESORB_PRESET_MAP

DESORB_MAX_REL_ERR = 0.15   # reject pulses with >15% rate uncertainty (~4.5 C)


def arrhenius_rate(temp_C, ea_eV=2.832, tref_C=720.0, rref_mls=0.5989):
    """Ga desorption rate (ML/s) at ``temp_C`` from an anchored Arrhenius law.

    Phi(T) = rref_mls * exp(-(ea_eV / k_B) * (1 / T_K - 1 / T_ref_K)).
    Returns NaN on unphysical parameters rather than raising.
    """
    try:
        tk = float(temp_C) + 273.15
        tref_k = float(tref_C) + 273.15
        ea = float(ea_eV)
        rref = float(rref_mls)
    except (TypeError, ValueError):
        return float('nan')
    if not (np.isfinite(tk) and np.isfinite(tref_k) and np.isfinite(ea)
            and np.isfinite(rref) and tk > 1.0 and tref_k > 1.0
            and ea > 0.0 and rref > 0.0):
        return float('nan')
    arg = -(ea / KB_EV_PER_K) * (1.0 / tk - 1.0 / tref_k)
    if arg > 700.0:
        return float('inf')
    return float(rref * np.exp(arg))


def arrhenius_temp_with_err(rate_mls, rate_err_mls=float('nan'),
                            ea_eV=2.832, tref_C=720.0, rref_mls=0.5989):
    """Invert :func:`arrhenius_rate` to ``(temp_C, temp_err_C)``.

    1/T_K = 1/T_ref_K - (k_B / E_a) * ln(rate / rref), and by error
    propagation sigma_T = (k_B * T_K^2 / E_a) * (sigma_rate / rate).
    """
    try:
        rate = float(rate_mls)
        rerr = float(rate_err_mls) if rate_err_mls is not None else float('nan')
        tref_k = float(tref_C) + 273.15
        ea = float(ea_eV)
        rref = float(rref_mls)
    except (TypeError, ValueError):
        return float('nan'), float('nan')
    if not (np.isfinite(rate) and np.isfinite(tref_k) and np.isfinite(ea)
            and np.isfinite(rref) and rate > 0.0 and tref_k > 1.0
            and ea > 0.0 and rref > 0.0):
        return float('nan'), float('nan')
    inv_t = (1.0 / tref_k) - (KB_EV_PER_K / ea) * np.log(rate / rref)
    if not (np.isfinite(inv_t) and inv_t > 1e-5):
        return float('nan'), float('nan')
    tk = 1.0 / inv_t
    tc = float(tk - 273.15)
    if np.isfinite(rerr) and rerr > 0.0:
        terr = float((KB_EV_PER_K * tk * tk / ea) * (rerr / rate))
    else:
        terr = float('nan')
    return tc, terr


def arrhenius_temp_C(rate_mls, ea_eV=2.832, tref_C=720.0, rref_mls=0.5989):
    """Substrate temperature (deg C) corresponding to ``rate_mls`` (ML/s)."""
    return arrhenius_temp_with_err(
        rate_mls, float('nan'), ea_eV=ea_eV, tref_C=tref_C, rref_mls=rref_mls)[0]


def calibrate_arrhenius_ref(known_temp_C, measured_rate_mls,
                            ea_eV=2.832, target_tref_C=None):
    """Anchor the Arrhenius reference point from a calibration measurement.

    When ``target_tref_C`` is None, returns ``(known_temp_C, measured_rate_mls)``
    directly so errors in ``ea_eV`` vanish at the calibration temperature.
    When ``target_tref_C`` is given, projects ``measured_rate_mls`` to that
    reference temperature using ``ea_eV``.  Returns ``None`` on bad input.
    """
    try:
        tc = float(known_temp_C)
        rm = float(measured_rate_mls)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(tc) and np.isfinite(rm) and tc > -270.0 and rm > 0.0):
        return None
    if target_tref_C is None:
        return tc, rm
    proj = arrhenius_rate(target_tref_C, ea_eV=ea_eV, tref_C=tc, rref_mls=rm)
    if not (np.isfinite(proj) and proj > 0.0):
        return None
    return float(target_tref_C), float(proj)


def parse_open_times(spec):
    """Parse a recipe shutter-open specification into None, a float, or a list.

    Accepts ``None`` / ``0`` / ``''`` / ``'detect'`` (-> ``None``), a single
    positive number or numeric string (-> ``float``), or a comma/whitespace
    list of positive numbers such as ``'10, 20, 30'`` (-> ``list[float]``) for
    stepped-t_open calibration sequences.  Raises ``ValueError`` on malformed
    text so the caller can warn rather than silently fall back to detection.
    """
    if spec is None:
        return None
    if isinstance(spec, (int, float, np.floating, np.integer)):
        v = float(spec)
        if not np.isfinite(v) or v < 0.0:
            raise ValueError("open time must be non-negative")
        return v if v > 0.0 else None
    if isinstance(spec, str):
        txt = spec.strip()
        if not txt or txt.lower() in ('detect', 'auto', 'none'):
            return None
        parts = [p for p in txt.replace(';', ',').replace(',', ' ').split() if p]
        vals = [float(p) for p in parts]
    else:
        vals = [float(p) for p in spec]
    if not vals:
        return None
    if any(not np.isfinite(v) or v < 0.0 for v in vals):
        raise ValueError("open times must be finite and non-negative")
    if len(vals) == 1:
        return vals[0] if vals[0] > 0.0 else None
    if any(v <= 0.0 for v in vals):
        raise ValueError("stepped open times must all be positive")
    return vals


def _stepped_desorb_fit(t_opens, t_dess, t_des_errs, flux_step_mls,
                        ea_eV, tref_C, rref_mls, flux_n_mls=0.0):
    """Weighted linear regression t_des = m * t_open + b across stepped pulses.

    In the droplet / metal-rich MME regime:
      t_des(t_open) = (Phi_step / (Phi_N + Phi_des) - 1) * t_open + b,
    so the slope m = dt_des / dt_open isolates the zeroth-order droplet
    desorption rate Phi_des = Phi_step / (1 + m) - Phi_N completely free of
    the bilayer formation (t_1) and clearing (tau_BL) offsets.
    """
    x = np.asarray(t_opens, dtype=np.float64)
    y = np.asarray(t_dess, dtype=np.float64)
    sy = np.asarray(t_des_errs, dtype=np.float64)
    if x.size < 2 or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    med_x = float(np.median(x))
    if float(x.max() - x.min()) < max(1.5, 0.20 * med_x):
        return None
    valid_err = np.isfinite(sy) & (sy > 0.0)
    if np.all(valid_err):
        w = 1.0 / (sy * sy)
    else:
        w = np.ones_like(x)
    sw = float(np.sum(w))
    xm = float(np.sum(w * x) / sw)
    ym = float(np.sum(w * y) / sw)
    dx = x - xm
    sxx = float(np.sum(w * dx * dx))
    if sxx <= 1e-12:
        return None
    m = float(np.sum(w * dx * (y - ym)) / sxx)
    b = ym - m * xm
    resid = y - (m * x + b)
    ss_tot = float(np.sum(w * (y - ym) ** 2))
    r2 = 1.0 - float(np.sum(w * resid * resid)) / ss_tot if ss_tot > 0 else 0.0

    # Parameter uncertainty: propagate timing errors and scale up if the
    # scatter around the line exceeds 1 sigma (reduced chi^2 > 1).
    var_m = 1.0 / sxx if np.all(valid_err) else 0.0
    var_b = (1.0 / sw + xm * xm / sxx) if np.all(valid_err) else 0.0
    if x.size >= 3:
        s2 = float(np.sum(w * resid * resid)) / (x.size - 2)
        scale = max(s2, 1.0) if np.all(valid_err) else s2
        var_m = scale / sxx
        var_b = scale * (1.0 / sw + xm * xm / sxx)
    m_err = float(np.sqrt(max(var_m, 0.0))) if var_m > 0 else float('nan')
    b_err = float(np.sqrt(max(var_b, 0.0))) if var_b > 0 else float('nan')

    # Physical droplet accumulation requires m > 0 (more Ga deposited -> longer
    # desorption).  A flat or negative slope means steady-state sub-droplet
    # coverage where desorption time has saturated (Brown Fig. 2-2b).
    rate = rerr = tc = terr = float('nan')
    fn = float(flux_n_mls or 0.0)
    if flux_step_mls is not None and flux_step_mls > 0.0 and m > 0.02:
        gross = float(flux_step_mls / (1.0 + m))
        if gross > fn:
            rate = gross - fn
            if np.isfinite(m_err) and m_err > 0.0:
                rerr = float(flux_step_mls * m_err / ((1.0 + m) ** 2))
            tc, terr = arrhenius_temp_with_err(
                rate, rerr, ea_eV=ea_eV, tref_C=tref_C, rref_mls=rref_mls)
    return {'n': int(x.size), 'slope': m, 'slope_err': m_err,
            'intercept_s': float(b), 'intercept_err_s': b_err, 'r2': float(r2),
            'saturated': bool(m <= 0.02),
            'rate_mls': rate, 'rate_err_mls': rerr,
            'temp_C': tc, 'temp_err_C': terr}


def ga_desorption_pulses(times, values, flux_ga_mls=None, open_s=None,
                         smooth_s=0.3, mode='flux', theta_bl_ml=2.4,
                         ea_eV=2.832, tref_C=720.0, rref_mls=0.5989,
                         flat_frac=0.10, window_frac=0.30,
                         flux_n_mls=0.0, flux_al_mls=0.0, open_al_s=None):
    """Locate A, F, D, G and infer Phi_des and T_sub for vacuum or MME cycles.

    Parameters
    ----------
    flux_ga_mls  Incident Ga flux in ML/s (0 for binary Al desorption / AlN MME).
    open_s       Primary Group-III (Ga or Al) shutter open time(s) from the
                 recipe: ``None``/0 to detect from the trace, a positive float
                 for repeated pulses, or a sequence of floats for stepped-t_open
                 calibration runs.
    smooth_s     Savitzky-Golay window (s) used only to locate pulse windows;
                 breakpoints are fitted to the raw resampled trace.
    mode         ``'flux'`` (unified group-III mass balance over [A, G]:
                 Phi_des = (Phi_Ga*t_Ga + Phi_Al*t_Al)/(G - A) - Phi_N, plus
                 automatic stepped-t_open regression) or ``'bilayer'``
                 (intrinsic vacuum bilayer clearing rate Theta_BL / (G - D)).
    theta_bl_ml  Saturated adlayer coverage in ML for ``'bilayer'`` mode
                 (2.4 ML Ga on GaN(0001), 1.1 ML on N-polar GaN(000-1),
                 ~2.0 ML Al on AlN(0001)).
    ea_eV, tref_C, rref_mls
                 Anchored Arrhenius calibration converting Phi_des -> T_sub.
    flux_n_mls   Active-N incorporation flux (ML/s): 0 for vacuum Ga or Al
                 pulses (including Al-assisted cleaning / "Al polishing"),
                 >0 for live GaN, AlN, or AlGaN MME shutter cycles.
    flux_al_mls  Incident Al flux (ML/s): >0 with ``flux_ga_mls == 0`` for
                 binary Al vacuum desorption or high-T AlN MME; >0 with
                 ``flux_ga_mls > 0`` for ternary AlGaN MME (where Al sticks
                 preferentially and Ga desorbs).
    open_al_s    Optional separate Al shutter open time(s) (s) for asynchronous
                 AlGaN MME.  ``None``/0 means Al uses the primary Group-III
                 open time ``t_open`` (``= III``).

    Returns a dict (or ``{}`` if no pulse is present) with ``pulses``,
    ``skipped``, ``n``, ``n_rejected``, ``rate_mean_mls``, ``rate_std_mls``,
    ``temp_mean_C``, ``temp_std_C``, ``t_open_mean``, ``t_des_mean``,
    ``t_drop_mean``, ``t_bilayer_mean``, ``slope_fit``, ``headline_temp_C``,
    ``headline_temp_err_C``, ``headline_rate_mls``, ``headline_method``,
    ``smooth_s``, ``mode``, ``species``.
    """
    if not _HAVE_SCIPY:
        return {}
    if mode not in ('flux', 'bilayer'):
        raise ValueError(f"unknown desorption mode {mode!r}")
    open_parsed = parse_open_times(open_s)
    open_al_parsed = parse_open_times(open_al_s)
    flux_ga = (float(flux_ga_mls)
               if flux_ga_mls is not None and float(flux_ga_mls) > 0.0
               else 0.0)
    flux_n = (float(flux_n_mls)
              if flux_n_mls is not None and float(flux_n_mls) > 0.0
              else 0.0)
    flux_al = (float(flux_al_mls)
               if flux_al_mls is not None and float(flux_al_mls) > 0.0
               else 0.0)
    theta_bl = float(theta_bl_ml) if theta_bl_ml and float(theta_bl_ml) > 0 else 2.4

    r = resample_uniform(times, values)
    sd = smooth_derivative(times, values, smooth_s, _resampled=r) if r is not None else None
    if r is None or sd is None:
        return {}
    tu, vu, fs = r
    _, s, d, _, w_eff = sd
    n = s.size
    w = max(int(round(w_eff * fs)), 3)
    lo5, hi95 = np.percentile(s, [5, 95])
    span = float(hi95 - lo5)
    if span <= 0.0:
        return {}
    min_plateau = max(5, w)

    cand_troughs, _ = find_peaks(-s, prominence=0.20 * span,
                                 distance=max(1, 2 * w))
    if cand_troughs.size == 0:
        return {}

    resid = vu - s
    noise = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    noise_s = noise / np.sqrt(w)
    s_light = savgol_filter(vu, 5, 2) if n >= 5 else vu
    noise_light = noise / np.sqrt(2.0)
    noise_d = noise * fs / np.sqrt(w * (w * w - 1) / 12.0)

    def plateau(lo, hi, dscale):
        """Bare-surface upper plateau level and flat sample indices in [lo, hi)."""
        if hi - lo < min_plateau or not np.isfinite(dscale) or dscale <= 0:
            return None, None
        seg = s[lo:hi]
        bottom = float(seg.min())
        # Require the bare-surface plateau to sit in the upper part of the
        # trace's span so a 1.0 ML bioscillation shoulder cannot pose as one.
        floor_gate = max(0.5 * (float(seg.max()) + bottom), lo5 + 0.55 * span)
        flat = (np.abs(d[lo:hi]) < max(flat_frac * dscale, 3.0 * noise_d)) \
            & (seg >= floor_gate)
        if np.count_nonzero(flat) < min_plateau:
            return None, None
        vals = seg[flat]
        bw = max(2.0 * noise_s, 0.02 * (float(vals.max()) - bottom), 1e-12)
        nb = int(min(max((float(vals.max()) - float(vals.min())) / bw, 1), 2000)) + 1
        hist, edges = np.histogram(vals, bins=nb)
        jb = int(np.argmax(hist))
        level = 0.5 * float(edges[jb] + edges[jb + 1])
        for _ in range(2):
            tol = max(3.0 * noise_s, 0.08 * (level - bottom))
            on = flat & (np.abs(seg - level) <= tol)
            if np.count_nonzero(on) < min_plateau:
                return None, None
            level = float(np.median(seg[on]))
        return level, np.where(on)[0] + lo

    # Merge candidate troughs that have no bare-surface plateau between them:
    # the 1.0 ML adsorption oscillation (stage t_1) and desorption
    # bioscillation (stage t_4) create secondary minima inside a single pulse.
    global_dscale = abs(float(np.min(d))) if np.min(d) < 0 else span * fs
    groups = [[int(cand_troughs[0])]]
    for idx_t in cand_troughs[1:]:
        idx_t = int(idx_t)
        prev_t = groups[-1][-1]
        seg_d = d[prev_t:idx_t]
        dsc = abs(float(seg_d.min())) if seg_d.size and seg_d.min() < 0 else global_dscale
        pl_lev, _ = plateau(prev_t, idx_t, dsc)
        if pl_lev is not None:
            groups.append([idx_t])
        else:
            groups[-1].append(idx_t)

    K = len(groups)
    f_first = np.array([g[0] for g in groups], dtype=int)
    f_last = np.array([g[-1] for g in groups], dtype=int)
    f_min = np.array([min(g, key=lambda j: float(s[j])) for g in groups], dtype=int)

    steep = np.empty(K)
    rise_i = np.empty(K, dtype=int)
    for k in range(K):
        lo = f_last[k - 1] if k else 0
        seg = d[lo:f_min[k] + 1]
        steep[k] = abs(float(seg.min())) if seg.size and seg.min() < 0 else global_dscale
        hi = f_first[k + 1] if k + 1 < K else n
        mid = 0.5 * (float(s[f_last[k]:hi].max()) + float(s[f_min[k]]))
        j = _first_index(s >= mid, f_last[k], hi)
        rise_i[k] = j if j is not None else hi - 1

    pre = []
    for k in range(K):
        lo = rise_i[k - 1] if k else 0
        pre.append(plateau(lo, f_first[k], steep[k]))
    last_post = plateau(rise_i[K - 1], n, steep[K - 1])

    def detect_opening(k_idx, p_k, flat_k, i_fl):
        """Time A (Ga shutter open) from plateau departure into adsorption."""
        if p_k is None or flat_k is None:
            return None, 'no plateau before opening'
        f0 = int(f_first[k_idx])
        fm = int(f_min[k_idx])
        tol_p = max(3.0 * noise_s, 0.08 * (p_k - i_fl))
        before = flat_k[flat_k < f0]
        if before.size == 0:
            return None, 'no plateau before opening'
        pl_last = int(before[-1])
        drop = _first_index(s < p_k - window_frac * (p_k - i_fl), pl_last, fm + 1)
        if drop is None:
            return None, 'no departure from plateau'
        start = pl_last
        lo_bound = int(before[0])
        while start > lo_bound and s[start - 1] >= p_k - tol_p:
            start -= 1

        # Any MME N-displacement bump (A -> B) sits right at departure from
        # the plateau [pl_last - 2*w .. drop], never seconds earlier in the
        # middle of the dead-time plateau where random noise peaks live.
        b_lo = max(start, pl_last - 2 * w)
        ib = b_lo + int(np.argmax(s_light[b_lo:drop + 1]))
        bump = (flux_n > 0.0
                and float(s_light[ib]) - p_k > max(4.0 * noise_light,
                                                   0.03 * (p_k - i_fl)))
        if bump:
            end = ib
        else:
            # Vacuum Ga adsorption drops immediately without an N-displacement
            # spike, and may curve or bounce at ~0.5 ML during bilayer
            # formation.  Stop at the top window_frac (30%) of the initial
            # drop so the right segment stays on the initial linear tangent
            # instead of bending early.
            lim = max(drop, min(fm, pl_last + 3))
            turn = _first_index(d >= 0.0, drop, lim + 1)
            end = max(drop, (turn - 1) if turn is not None else lim)
            end = min(max(end, min(fm, pl_last + 3)), n - 1)

        if min(end, pl_last) - start < min_plateau:
            return None, 'no plateau before opening'

        h = None
        for _ in range(3):
            cand = hinge_fit(tu[start:end + 1], vu[start:end + 1], min_pts=2)
            if cand is None:
                break
            right_ok = (cand['slope_right'] > cand['slope_left'] if bump
                        else cand['slope_right'] < cand['slope_left'])
            if right_ok and abs(cand['slope_left']) <= 0.25 * abs(cand['slope_right']):
                h = cand
                break
            nxt = int(np.searchsorted(tu, cand['t'])) + 1
            if (cand['slope_left'] <= 0 or nxt <= start
                    or min(end, pl_last) - nxt < min_plateau):
                break
            start = nxt
        if h is None:
            return None, 'opening not resolved (A)'
        a_t, a_err = h['t'], h['t_err']
        if not np.isfinite(a_err) and end - int(np.searchsorted(tu, a_t)) <= 2:
            a_err = 1.0 / fs
        return (a_t, a_err), None

    if isinstance(open_parsed, list):
        open_list = open_parsed
    elif open_parsed is not None:
        open_list = [float(open_parsed)] * K
    else:
        open_list = None

    if isinstance(open_al_parsed, list):
        open_al_list = open_al_parsed
    elif open_al_parsed is not None:
        open_al_list = [float(open_al_parsed)] * K
    else:
        open_al_list = None

    # For binary Al pulses (Phi_Ga == 0, Phi_Al > 0), if the caller supplied
    # open_al_s without open_s, use open_al_s as the primary III open time so
    # F = A + t_open is still anchored by the recipe.
    if flux_ga <= 0.0 and flux_al > 0.0 and open_list is None and open_al_list is not None:
        open_list = open_al_list

    pulses, skipped = [], []
    for k in range(K):
        fm = int(f_min[k])
        fl_last = int(f_last[k])
        p_k, flat_k = pre[k]
        p_next, flat_next = pre[k + 1] if k + 1 < K else last_post
        i_fl = float(s[fm])
        p_ref = p_k if p_k is not None else p_next
        if p_ref is None:
            skipped.append((float(tu[fm]), 'no plateau on either side'))
            continue

        note = []
        A = A_err = F = F_err = D = D_err = G = G_err = np.nan
        regime = 'unresolved'

        # ---- 1. Opening A --------------------------------------------------
        op, why = detect_opening(k, p_k, flat_k, i_fl)
        if op is None:
            skipped.append((float(tu[fm]), why))
            continue
        A, A_err = op
        i_A = int(np.searchsorted(tu, A))

        # ---- 2. Bare-surface recovery G (bioscillation-safe) ---------------
        i_G = n - 1
        if p_next is None or flat_next is None:
            note.append('no plateau after desorption')
        else:
            later = flat_next[flat_next > fl_last]
            if later.size < min_plateau:
                note.append('desorption not finished')
            else:
                pl_first = int(later[0])
                g1 = int(later[-1])
                # A 1.0 ML bioscillation during bilayer desorption creates a
                # local peak then a dip at ~0.5 ML before the final PM-layer
                # climb into G.  Start the G knee search AFTER the last such
                # dip so _last_knee sees a single monotonic rise + plateau.
                climb_base = fm
                if pl_first - fm >= 6:
                    sub_rec = s[fm:pl_first + 1]
                    dip_prom = max(4.0 * noise_s, 0.06 * (p_next - i_fl))
                    dips, _ = find_peaks(-sub_rec, prominence=dip_prom)
                    if dips.size:
                        climb_base = fm + int(dips[-1])
                base_val = float(s[climb_base])
                lev_g = p_next - G_START * (p_next - base_val)
                g0 = _first_index(s >= lev_g, climb_base, pl_first + 1)
                if g0 is None:
                    note.append('desorption not finished')
                else:
                    hg = _last_knee(tu, vu, g0, g1)
                    if hg and g1 - int(np.searchsorted(tu, hg['t'])) >= min_plateau:
                        G, G_err = hg['t'], hg['t_err']
                        i_G = int(np.searchsorted(tu, G))
                    else:
                        note.append('no knee into bare-surface plateau (G)')

        # ---- 3. Shutter close F and droplet-clearing onset D ---------------
        open_k = None
        if open_list is not None:
            if k < len(open_list):
                open_k = open_list[k]
            else:
                note.append(f'stepped open_s has {len(open_list)} value(s) '
                            f'for {K} pulses')

        if open_k is not None:
            if open_k < 3.0 / fs:
                skipped.append((float(tu[fm]), 'open time too short for frame rate'))
                continue
            F = A + open_k
            F_err = A_err
            i_F = int(np.searchsorted(tu, F))
            if i_F >= n or (np.isfinite(G) and F >= G - 2.0 / fs):
                note.append('recipe open time exceeds pulse duration')
            elif float(s[min(i_F, n - 1)]) > p_ref - 0.25 * (p_ref - i_fl):
                note.append('recipe open time lands back on plateau')
            else:
                # Check for a post-shutter droplet shelf [F -> D] before the
                # steep bilayer recovery [D -> G].
                hi_search = min(i_G + 1, n)
                if hi_search - i_F >= 4:
                    fl_post = float(np.min(s[i_F:hi_search]))
                    r30 = _first_index(
                        s > fl_post + window_frac * (p_ref - fl_post),
                        i_F, hi_search)
                    r08 = (_first_index(
                        s <= fl_post + F_FRAC * (p_ref - fl_post),
                        r30, i_F - 1, -1) if r30 is not None else None)
                    shelf_s = (tu[r08] - F) if r08 is not None else 0.0
                    if r08 is not None and r30 is not None and \
                            shelf_s > max(1.2 * w_eff, 4.0 / fs):
                        # Bound the left side of the kink window so a 60 s
                        # droplet floor does not outweigh a 3 s bilayer lift-off.
                        span_left = min(r08 - i_F, max(8 * w, int(4.0 * fs)))
                        d0 = max(i_F, r08 - span_left)
                        d1 = min(hi_search - 1, max(r30, r08 + 4 * w))
                        hd = (_kink_best(tu[d0:d1 + 1], vu[d0:d1 + 1])
                              if d1 - d0 >= 7 else None)
                        if (hd is not None
                                and hd['slope_right'] > hd['slope_left']
                                and hd['t'] > F + max(w_eff, 3.0 / fs)):
                            D, D_err = hd['t'], hd['t_err']
                            if not np.isfinite(D_err):
                                D_err = 1.0 / fs
                            regime = 'droplet'
                        else:
                            D, D_err = F, F_err
                            regime = 'bilayer'
                    else:
                        D, D_err = F, F_err
                        regime = 'bilayer'
        else:
            # Detect recovery onset from the trough floor.  Walk backward from
            # the 30%-recovery crossing so a long flat floor whose random
            # minimum sits seconds early still places the window at the real
            # recovery onset.
            i_down = _first_index(
                s < p_ref - 0.50 * (p_ref - i_fl), i_A, fl_last + 1) or i_A
            hi_search = min(i_G + 1, n)
            r30 = _first_index(
                s > i_fl + window_frac * (p_ref - i_fl), fl_last, hi_search)
            r08 = (_first_index(
                s <= i_fl + F_FRAC * (p_ref - i_fl), r30, i_down - 1, -1)
                if r30 is not None else None)
            if r08 is None or r30 is None:
                skipped.append((float(tu[fm]), 'recovery onset not resolved'))
                continue
            a0 = _first_index(
                s > i_fl + window_frac * (p_ref - i_fl), r08, i_A - 1, -1)
            if a0 is None:
                a0 = i_down
            fast = _first_index(
                d < -max(flat_frac * steep[k], 3.0 * noise_d),
                r08, a0 - 1, -1)
            if fast is not None and r08 - fast > 4 * w:
                a0 = max(fast + 1, r08 - max(8 * w, int(4.0 * fs)))
            a1_used = min(hi_search - 1, max(r08 + 1, min(r30, r08 + 4 * w)))
            if a1_used - r08 < 3:
                a1_used = min(hi_search - 1, r30)
            hd = (_kink_best(tu[a0:a1_used + 1], vu[a0:a1_used + 1])
                  if a1_used - a0 >= 7 else None)
            for _ in range(3):
                if hd is None or hd['slope_left'] <= 0:
                    break
                ih = int(np.searchsorted(tu, hd['t']))
                lo2 = (a0 + ih) // 2
                if ih - lo2 < 4 * w or a1_used - lo2 < 7:
                    break
                hd2 = _kink_best(tu[lo2:a1_used + 1], vu[lo2:a1_used + 1])
                if hd2 is None or not hd2['slope_right'] > hd2['slope_left']:
                    break
                hd, a0 = hd2, lo2
            if not (hd and hd['slope_right'] > hd['slope_left']):
                skipped.append((float(tu[fm]), 'trough recovery kink not resolved'))
                continue
            d_t, d_err = hd['t'], hd['t_err']
            ih = int(np.searchsorted(tu, d_t))
            shift = 0.0
            for lo_v, hi_v in ((a0, ih + int(0.7 * (a1_used - ih))),
                               (a0 + int(0.3 * (ih - a0)), a1_used)):
                if hi_v - ih < 3 or ih - lo_v < 3:
                    continue
                hv = _kink_best(tu[lo_v:hi_v + 1], vu[lo_v:hi_v + 1])
                if hv is not None and hv['slope_right'] > hv['slope_left']:
                    shift = max(shift, abs(hv['t'] - d_t))
            d_err = float(np.hypot(d_err, shift))
            D, D_err = d_t, d_err

            # Check whether an earlier shutter-close slope kink F exists
            # between a sagging droplet-growth phase (slope < 0) and a slow
            # droplet-evaporation phase (slope > 0) prior to the steep
            # bilayer lift-off at D (Yu Fig. 2.9).  Start strictly after the
            # fast initial bilayer drop (C) so hinge_fit cannot latch onto C.
            F, F_err = D, D_err
            regime = 'bilayer'
            i_D = int(np.searchsorted(tu, D))
            in_floor = (s <= i_fl + 0.22 * (p_ref - i_fl)) & (
                d >= -max(flat_frac * steep[k], 3.0 * noise_d))
            i_c = _first_index(in_floor, i_down, i_D)
            if i_c is not None and i_D - i_c > max(6 * w, int(3.0 * fs)):
                floor_seg = s[i_c:i_D]
                f_sag_min = i_c + int(np.argmin(floor_seg))
                if (f_sag_min - i_c >= max(3 * w, 5)
                        and i_D - f_sag_min >= max(3 * w, 5)):
                    sag_drop = float(s[i_c] - s[f_sag_min])
                    pre_d_rise = float(s[i_D] - s[f_sag_min])
                    if (sag_drop > max(4.0 * noise_s, 0.03 * (p_ref - i_fl))
                            and pre_d_rise > max(3.0 * noise_s,
                                                 0.02 * (p_ref - i_fl))):
                        hf = hinge_fit(tu[i_c:i_D + 1],
                                       vu[i_c:i_D + 1], min_pts=4)
                        if (hf is not None
                                and hf['slope_left'] < 0
                                and hf['slope_right'] > 0
                                and A + 3.0 / fs < hf['t'] < D - max(w_eff, 3.0 / fs)):
                            F, F_err = hf['t'], hf['t_err']
                            regime = 'droplet'

            # Symmetric case: when the sagging trough was deep enough (>7% of
            # the swing) that _kink_best landed on the V-turnaround F itself,
            # look forward [F -> r30] for the steeper bilayer lift-off kink D.
            if regime == 'bilayer':
                i_F_det = int(np.searchsorted(tu, F))
                if r30 - i_F_det > max(int(1.5 * w_eff * fs), 6):
                    hd2 = hinge_fit(tu[i_F_det:r30 + 1],
                                    vu[i_F_det:r30 + 1], min_pts=4)
                    if (hd2 is not None
                            and hd2['slope_right'] > 2.5 * max(hd2['slope_left'], 0.0)
                            and hd2['slope_right'] > hd2['slope_left']
                            and F + max(w_eff, 3.0 / fs) < hd2['t'] < tu[r30]):
                        D, D_err = hd2['t'], hd2['t_err']
                        if not np.isfinite(D_err):
                            D_err = 1.0 / fs
                        regime = 'droplet'

        t_open = (F - A) if (np.isfinite(F) and F > A) else np.nan
        if np.isfinite(F) and not (t_open >= 3.0 / fs):
            skipped.append((float(tu[fm]), 'open time too short to resolve'))
            continue

        t_des = (G - F) if (np.isfinite(G) and np.isfinite(F) and G > F) else np.nan
        t_drop = (max(0.0, D - F)
                  if (np.isfinite(D) and np.isfinite(F) and regime == 'droplet')
                  else (0.0 if np.isfinite(F) and regime == 'bilayer' else np.nan))
        t_bilayer = (G - D) if (np.isfinite(G) and np.isfinite(D) and G > D) else np.nan

        if np.isfinite(G) and np.isfinite(F) and not (G > F):
            note.append('G not after F')
        if np.isfinite(G) and np.isfinite(D) and not (G > D):
            note.append('G not after D')

        # ---- 4. Desorption rate Phi_des (ML/s) & substrate temperature -----
        rate_mls = rate_err_mls = temp_C = temp_err_C = np.nan
        iiiv_app = iiiv_true = x_al = des_frac = np.nan
        t_open_al = np.nan
        t_des_err = (float(np.hypot(G_err, F_err))
                     if (np.isfinite(G_err) and np.isfinite(F_err)) else np.nan)

        open_al_k = None
        if flux_al > 0.0 and open_al_list is not None:
            if k < len(open_al_list):
                open_al_k = open_al_list[k]
            else:
                note.append(f'stepped open_al_s has {len(open_al_list)} '
                            f'value(s) for {K} pulses')

        if not note:
            if mode == 'flux':
                if (flux_ga + flux_al) <= 0.0:
                    note.append('set Ga or Al flux > 0 (or switch to bilayer mode)')
                elif np.isfinite(t_open) and np.isfinite(t_des) and (G - A) > 0:
                    tot = G - A
                    t_open_al = (open_al_k if open_al_k is not None
                                 else (t_open if flux_al > 0.0 else 0.0))
                    m_al = flux_al * t_open_al
                    m_ga = flux_ga * t_open if flux_ga > 0.0 else 0.0
                    m_iii = m_ga + m_al
                    gross_rate = float(m_iii / tot)

                    if flux_n > 0.0:
                        iiiv_app = float(tot / t_open)
                        iiiv_true = float(m_iii / (flux_n * t_open))
                        # Ternary AlN mole fraction applies only when both Al
                        # and Ga are co-supplied (AlGaN MME, where Al sticks
                        # preferentially while excess Ga desorbs).
                        if flux_ga > 0.0 and flux_al > 0.0:
                            x_al = min(1.0, float(m_al / (flux_n * tot)))

                    if flux_n > 0.0 and gross_rate <= flux_n:
                        note.append(
                            'no net group-III desorption above active-N consumption')
                    else:
                        rate_mls = gross_rate - flux_n
                        if flux_n > 0.0 and gross_rate > 0.0:
                            des_frac = float(rate_mls / gross_rate)
                        if open_k is not None:
                            # Recipe open time(s) fix M_III; only G - A carries
                            # timing error.
                            if np.isfinite(G_err) and np.isfinite(A_err):
                                rate_err_mls = float(
                                    gross_rate * np.hypot(G_err, A_err) / tot)
                        else:
                            if all(np.isfinite(e) for e in (A_err, F_err, G_err)):
                                if open_al_k is not None and flux_ga > 0.0:
                                    da = (m_al - flux_ga * (G - F)) / (tot * tot)
                                    df = flux_ga / tot
                                else:
                                    f_iii = flux_ga + flux_al
                                    da = -f_iii * (G - F) / (tot * tot)
                                    df = f_iii / tot
                                dg = -m_iii / (tot * tot)
                                rate_err_mls = float(np.sqrt(
                                    (da * A_err) ** 2 + (df * F_err) ** 2
                                    + (dg * G_err) ** 2))
            else:   # mode == 'bilayer'
                if flux_n > 0.0:
                    note.append(
                        'bilayer clearing-time mode requires vacuum (Phi_N = 0)')
                elif np.isfinite(t_bilayer) and t_bilayer > 0:
                    rate_mls = float(theta_bl / t_bilayer)
                    if np.isfinite(G_err) and np.isfinite(D_err):
                        rate_err_mls = float(
                            rate_mls * np.hypot(G_err, D_err) / t_bilayer)

            max_rel = (0.25 if (mode == 'flux' and flux_n > 0.0)
                       else DESORB_MAX_REL_ERR)
            if np.isfinite(rate_mls):
                if not np.isfinite(rate_err_mls):
                    note.append('point timing not resolved')
                    rate_mls = np.nan
                elif rate_err_mls > max_rel * rate_mls:
                    note.append('timing too uncertain (rate ± %.0f %%)'
                                % (100.0 * rate_err_mls / rate_mls))
                    rate_mls = rate_err_mls = np.nan
                else:
                    temp_C, temp_err_C = arrhenius_temp_with_err(
                        rate_mls, rate_err_mls,
                        ea_eV=ea_eV, tref_C=tref_C, rref_mls=rref_mls)

        pulses.append({
            'k': k, 'A': A, 'A_err': A_err, 'F': F, 'F_err': F_err,
            'D': D, 'D_err': D_err, 'G': G, 'G_err': G_err,
            'P': p_ref, 'I_floor': i_fl, 'regime': regime,
            't_open': t_open, 't_open_al': t_open_al,
            't_des': t_des, 't_des_err': t_des_err,
            't_drop': t_drop, 't_bilayer': t_bilayer, 't_dead': np.nan,
            'rate_mls': rate_mls, 'rate_err_mls': rate_err_mls,
            'temp_C': temp_C, 'temp_err_C': temp_err_C,
            'iiiv_apparent': iiiv_app, 'iiiv_true': iiiv_true,
            'x_al': x_al, 'desorbed_frac': des_frac,
            'note': '; '.join(note),
        })

    # In detect mode on repeated identical pulses, flag an outlier open time
    # just as mme_cycles does.
    if open_list is None and mode == 'flux':
        ok = [p for p in pulses if np.isfinite(p['rate_mls']) and np.isfinite(p['t_open'])]
        if len(ok) >= 4:
            to = np.array([p['t_open'] for p in ok])
            med = float(np.median(to))
            rsd = 1.4826 * float(np.median(np.abs(to - med)))
            # Only reject an outlier if the other pulses share a uniform open
            # time (rsd < 10% of median), so an intentional stepped-t_open
            # sequence in detect mode is never mistaken for an outlier.
            if rsd < 0.10 * med:
                for p in ok:
                    own = float(np.hypot(p['F_err'], p['A_err']))
                    lim = max(4.0 * rsd, 3.0 * own, 2.0 / fs)
                    if abs(p['t_open'] - med) > lim:
                        p['note'] = '; '.join(x for x in (
                            p['note'], 'open time %.2f s, others %.2f s'
                            % (p['t_open'], med)) if x)
                        p['rate_mls'] = p['rate_err_mls'] = np.nan
                        p['temp_C'] = p['temp_err_C'] = np.nan

    for a, b in zip(pulses, pulses[1:]):
        if b['k'] == a['k'] + 1 and np.isfinite(a['G']) and b['A'] > a['G']:
            a['t_dead'] = b['A'] - a['G']

    if not pulses:
        return {'pulses': [], 'skipped': skipped, 'n': 0,
                'n_rejected': 0} if skipped else {}

    def stat(key, fn, pool=pulses):
        v = np.array([p[key] for p in pool], dtype=np.float64)
        v = v[np.isfinite(v)]
        return float(fn(v)) if v.size else float('nan')

    good = [p for p in pulses if np.isfinite(p['rate_mls'])]

    # Stepped-t_open linear fit across pulses with resolved t_open and t_des.
    # Works for binary Ga, binary Al (flux_ga == 0, flux_al > 0), and ternary
    # AlGaN (where constant Al open time scales only Phi_Ga, while synchronous
    # Al=III shutter scales Phi_Ga + Phi_Al).
    step_pool = [p for p in pulses
                 if np.isfinite(p['t_open']) and np.isfinite(p['t_des'])
                 and not p['note']]
    slope_fit = None
    if mode == 'flux' and (flux_ga + flux_al) > 0.0 and len(step_pool) >= 2:
        al_const = (flux_ga > 0.0 and open_al_list is not None
                    and len(set(open_al_list)) == 1)
        al_varied_mismatch = (flux_ga > 0.0 and open_al_list is not None
                              and not al_const
                              and open_al_list != (open_list or []))
        if not al_varied_mismatch:
            f_step = flux_ga if al_const else (flux_ga + flux_al)
            slope_fit = _stepped_desorb_fit(
                [p['t_open'] for p in step_pool],
                [p['t_des'] for p in step_pool],
                [p['t_des_err'] for p in step_pool],
                f_step, ea_eV, tref_C, rref_mls, flux_n_mls=flux_n)

    rate_mean = stat('rate_mls', np.mean, good)
    rate_std = stat('rate_mls', np.std, good) if len(good) > 1 else (
        good[0]['rate_err_mls'] if len(good) == 1 else float('nan'))
    temp_mean = stat('temp_C', np.mean, good)
    temp_std = stat('temp_C', np.std, good) if len(good) > 1 else (
        good[0]['temp_err_C'] if len(good) == 1 else float('nan'))

    if (slope_fit is not None and not slope_fit['saturated']
            and np.isfinite(slope_fit['rate_mls'])):
        h_rate = slope_fit['rate_mls']
        h_rerr = slope_fit['rate_err_mls']
        h_temp = slope_fit['temp_C']
        h_terr = slope_fit['temp_err_C']
        h_how = 'slope_fit'
    else:
        h_rate, h_rerr = rate_mean, rate_std
        h_temp, h_terr = temp_mean, temp_std
        h_how = 'bilayer_mean' if mode == 'bilayer' else 'pulse_mean'

    return {
        'pulses': pulses, 'skipped': skipped,
        'n': len(good), 'n_rejected': len(pulses) - len(good),
        'rate_mean_mls': rate_mean, 'rate_std_mls': rate_std,
        'temp_mean_C': temp_mean, 'temp_std_C': temp_std,
        't_open_mean': stat('t_open', np.mean),
        't_des_mean': stat('t_des', np.mean),
        't_drop_mean': stat('t_drop', np.mean),
        't_bilayer_mean': stat('t_bilayer', np.mean),
        't_dead_mean': stat('t_dead', np.mean),
        'iiiv_apparent_mean': stat('iiiv_apparent', np.mean, good),
        'iiiv_true_mean': stat('iiiv_true', np.mean, good),
        'x_al_mean': (stat('x_al', np.mean, good)
                      if (flux_ga > 0.0 and flux_al > 0.0) else float('nan')),
        'desorbed_frac_mean': stat('desorbed_frac', np.mean, good),
        'flux_ga_mls': flux_ga, 'flux_n_mls': flux_n, 'flux_al_mls': flux_al,
        'species': ('AlGa' if (flux_ga > 0.0 and flux_al > 0.0)
                    else 'Al' if flux_al > 0.0 else 'Ga'),
        'slope_fit': slope_fit,
        'headline_rate_mls': h_rate, 'headline_rate_err_mls': h_rerr,
        'headline_temp_C': h_temp, 'headline_temp_err_C': h_terr,
        'headline_method': h_how,
        'smooth_s': w_eff, 'mode': mode,
        'open_method': 'recipe' if open_list is not None else 'detected',
    }


iii_desorption_pulses = ga_desorption_pulses


# ---------------------------------------------------------------------------
# Line profiles and spots
# ---------------------------------------------------------------------------

def _gauss(x, amp, cen, sigma, off):
    return off + amp * np.exp(-0.5 * ((x - cen) / sigma) ** 2)


FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))    # 2.3548


def gaussian_fit(x, y):
    """Least-squares Gaussian-on-a-pedestal fit to a 1-D profile.

    Returns a dict with ``amp``, ``center``, ``sigma``, ``offset``, ``fwhm``
    and ``r2``; ``None`` if scipy is unavailable or the fit does not converge.
    """
    if not _HAVE_SCIPY:
        return None
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 5 or x.size != y.size or not np.all(np.isfinite(y)):
        return None

    off0 = float(np.percentile(y, 10))
    amp0 = float(y.max() - off0)
    if amp0 <= 0:
        return None
    cen0 = float(x[int(np.argmax(y))])
    # Second moment of the above-background signal is a good sigma seed.
    w = np.clip(y - off0, 0, None)
    tot = float(w.sum())
    sig0 = (float(np.sqrt(np.sum(w * (x - cen0) ** 2) / tot)) if tot > 0
            else float(np.ptp(x)) / 6.0)
    sig0 = max(sig0, float(abs(x[1] - x[0])) if x.size > 1 else 1.0)

    try:
        p, _ = curve_fit(
            _gauss, x, y, p0=[amp0, cen0, sig0, off0], maxfev=400,
            bounds=([0.0, float(x.min()), 1e-6, -np.inf],
                    [np.inf, float(x.max()), float(np.ptp(x)) or np.inf, np.inf]))
    except (RuntimeError, ValueError, TypeError):
        # RuntimeError: maxfev reached without converging.  ValueError/TypeError:
        # degenerate input or bounds that cannot bracket the seed.  Those are
        # the ways a real profile legitimately fails to fit, and None is the
        # right answer for them.
        #
        # Anything else is a bug and must NOT be turned into "no fit": this
        # used to be a bare `except Exception`, and when numpy 2.0 removed the
        # ndarray.ptp() method the AttributeError from the bounds above was
        # swallowed here.  Every Gaussian fit in the app -- FWHM, coherence
        # length, streak position -- silently stopped working, with no error
        # anywhere, on any machine with numpy 2 installed.
        return None

    amp, cen, sigma, off = (float(v) for v in p)
    resid = y - _gauss(x, *p)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    return {'amp': amp, 'center': cen, 'sigma': sigma, 'offset': off,
            'fwhm': FWHM_PER_SIGMA * sigma, 'r2': r2}


def fwhm_half_max(values, x=None):
    """FWHM by linear interpolation of the half-maximum crossings.

    Returns ``(fwhm, left, right, half_value)`` in units of ``x`` (pixel
    index when ``x`` is None), or ``None``.  Model-free fallback for profiles
    a Gaussian will not fit.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 3:
        return None
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo <= 0:
        return None
    half = lo + (hi - lo) * 0.5
    above = np.where(arr >= half)[0]
    if above.size < 2:
        return None

    left = float(above[0])
    if above[0] > 0:
        j = int(above[0]) - 1
        step = float(arr[j + 1] - arr[j])
        if abs(step) > 1e-12:
            left = j + (half - arr[j]) / step
    right = float(above[-1])
    if above[-1] < arr.size - 1:
        j = int(above[-1])
        step = float(arr[j] - arr[j + 1])
        if abs(step) > 1e-12:
            right = j + (arr[j] - half) / step

    if x is not None:
        x = np.asarray(x, dtype=np.float64)
        scale = float(x[1] - x[0]) if x.size > 1 else 1.0
        return (right - left) * scale, x[0] + left * scale, \
               x[0] + right * scale, half
    return right - left, left, right, half


def profile_metrics(values, x=None, prefer_fit=True):
    """Position and width of the dominant feature in a line profile.

    Tries a Gaussian fit first (sub-pixel, insensitive to noise on the tails)
    and falls back to half-maximum crossings when the fit fails or is poor.
    ``method`` in the result says which one produced the numbers.
    """
    arr = np.asarray(values, dtype=np.float64)
    if x is None:
        x = np.arange(arr.size, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)

    if prefer_fit:
        fit = gaussian_fit(x, arr)
        if fit is not None and fit['r2'] > 0.60 and fit['fwhm'] < float(np.ptp(x)):
            return {'center': fit['center'], 'fwhm': fit['fwhm'],
                    'amplitude': fit['amp'], 'background': fit['offset'],
                    'r2': fit['r2'], 'method': 'gaussian',
                    'half': fit['offset'] + fit['amp'] * 0.5}

    hm = fwhm_half_max(arr, x)
    if hm is None:
        return None
    fwhm, left, right, half = hm
    return {'center': 0.5 * (left + right), 'fwhm': fwhm,
            'amplitude': float(arr.max() - arr.min()),
            'background': float(arr.min()), 'r2': float('nan'),
            'method': 'half-max', 'half': half}


def find_streaks(values, x=None, prominence_frac=0.10, max_peaks=12):
    """Locate diffraction streaks in a line profile, sub-pixel refined.

    Returns a list of dicts ``{'pos', 'height', 'prominence'}`` sorted by
    position.  ``pos`` is in units of ``x``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if x is None:
        x = np.arange(arr.size, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if arr.size < 5 or not _HAVE_SCIPY:
        return []
    span = float(arr.max() - arr.min())
    if span <= 0:
        return []

    idx, props = find_peaks(arr, prominence=span * float(prominence_frac))
    if idx.size == 0:
        return []
    if idx.size > max_peaks:                       # keep the strongest few
        keep = np.argsort(props['prominences'])[-max_peaks:]
        idx, prom = idx[keep], props['prominences'][keep]
        order = np.argsort(idx)
        idx, prom = idx[order], prom[order]
    else:
        prom = props['prominences']

    step = float(x[1] - x[0]) if x.size > 1 else 1.0
    out = []
    for i, p in zip(idx, prom):
        i = int(i)
        pos = float(x[i])
        if 0 < i < arr.size - 1:                   # parabolic sub-pixel
            y0, y1, y2 = arr[i - 1], arr[i], arr[i + 1]
            den = y0 - 2.0 * y1 + y2
            if abs(den) > 1e-12:
                pos += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) * step
        out.append({'pos': pos, 'height': float(arr[i]), 'prominence': float(p)})
    return out


def roi_metrics(sub):
    """Every scalar VRHEED can track for one ROI, from one 2-D patch.

    ``cx``/``cy`` (centroid) and ``px``/``py`` (brightest pixel) are in
    *fractional ROI coordinates* (0-1), so they stay meaningful when the ROI
    is moved or the binning changes.  The ROI minimum is removed before the
    centroid, otherwise a bright background pins it at the geometric centre.
    """
    a = np.asarray(sub, dtype=np.float64)
    if a.size == 0:
        return None
    h, wd = a.shape[:2]

    w = a - a.min()
    wsum = float(w.sum())
    if wsum > 0:
        ys = (np.arange(h) + 0.5) / h
        xs = (np.arange(wd) + 0.5) / wd
        cy = float((w.sum(axis=1) * ys).sum() / wsum)
        cx = float((w.sum(axis=0) * xs).sum() / wsum)
    else:
        cx = cy = 0.5

    pr, pc = np.unravel_index(int(np.argmax(a)), a.shape)
    return {'mean': float(a.mean()), 'max': float(a.max()),
            'min': float(a.min()), 'sum': float(a.sum()),
            'std': float(a.std()),
            'cx': cx, 'cy': cy,
            'px': (pc + 0.5) / wd, 'py': (pr + 0.5) / h}


def saturated_fraction(frame, max_value=None):
    """Fraction of pixels within 1 % of full scale.

    Saturated pixels clip the top of every RHEED oscillation, which flattens
    the peaks and biases both the FFT amplitude and any width measurement.
    """
    a = np.asarray(frame)
    if a.size == 0:
        return 0.0
    if max_value is None:
        max_value = 65535.0 if a.dtype == np.uint16 else 255.0
    return float(np.count_nonzero(a >= max_value * 0.99)) / a.size


# ---------------------------------------------------------------------------
# Lattice metrology
# ---------------------------------------------------------------------------
#
# RHEED small-angle geometry.  A streak of order n sits a distance
#   x = n * lambda * L / d
# from the specular streak, where d is the real-space in-plane periodicity,
# L the sample-to-screen distance and lambda the electron wavelength.  Hence
#   d = n * lambda * L / x.
# Everything below is that one relation, expressed two ways: absolute (you
# know L) and relative (you know a reference lattice constant).

def spacing_to_lattice(delta_px, pixel_mm, camera_distance_mm,
                       energy_keV, order=1):
    """In-plane lattice spacing (A) from a streak separation in pixels."""
    delta_px = float(delta_px)
    if delta_px <= 0 or pixel_mm <= 0 or camera_distance_mm <= 0:
        return float('nan')
    lam = wavelength_A(float(energy_keV) * 1000.0)
    x_mm = delta_px * float(pixel_mm)
    return float(order) * lam * float(camera_distance_mm) / x_mm


def calibration_constant(known_a_A, delta_px, order=1):
    """Lattice-times-separation constant K from a known surface.

    Calibrating against a substrate whose lattice constant you trust removes
    the need to measure L and the pixel pitch at all: K = a * dx / n is fixed
    by the geometry, so any later separation gives a = K * n / dx.
    """
    if delta_px <= 0:
        return float('nan')
    return float(known_a_A) * float(delta_px) / float(order)


def lattice_from_calibration(delta_px, K, order=1):
    """Invert :func:`calibration_constant`."""
    if delta_px <= 0 or not np.isfinite(K):
        return float('nan')
    return float(K) * float(order) / float(delta_px)


def strain_percent(a, a_ref):
    """In-plane strain (a - a_ref) / a_ref, in percent."""
    if not np.isfinite(a) or not np.isfinite(a_ref) or a_ref == 0:
        return float('nan')
    return (a - a_ref) / a_ref * 100.0


def coherence_length(fwhm_px, pixel_mm=None, camera_distance_mm=None,
                     energy_keV=None, K=None):
    """In-plane coherence length (A) from a streak FWHM in pixels.

    A streak of finite width means the surface is ordered only over a finite
    distance.  The width in reciprocal space is dk = (2*pi/lambda) * w / L for
    a screen width w, and the coherence length is 2*pi/dk -- which reduces to
    exactly the same lambda*L/x relation used for lattice spacing.  So the
    calibration constant K from a known substrate converts widths as well as
    separations, and no extra calibration step is needed.

    Pass either ``K`` (preferred) or the full geometry.
    """
    if K is not None:
        return lattice_from_calibration(fwhm_px, K)
    if None in (pixel_mm, camera_distance_mm, energy_keV):
        return float('nan')
    return spacing_to_lattice(fwhm_px, pixel_mm, camera_distance_mm, energy_keV)


def mean_streak_spacing(streaks):
    """Average nearest-neighbour spacing of a streak list, in the same units.

    Averaging every adjacent gap beats using the outermost pair divided by the
    order: it is insensitive to one missing streak at the edge of the ROI.
    """
    if len(streaks) < 2:
        return float('nan')
    pos = np.sort(np.array([s['pos'] for s in streaks], dtype=np.float64))
    return float(np.mean(np.diff(pos)))


# ---------------------------------------------------------------------------
# Kinematic RHEED simulation
# ---------------------------------------------------------------------------
#
# Coordinates: the surface is the x-z plane, the surface normal is +y, and the
# electron beam runs along +z at grazing angle theta below the surface:
#
#     k_i = k (0, -sin(theta), cos(theta))
#
# A 2-D surface lattice gives reciprocal *rods* at G = h b1 + k b2 lying in the
# x-z plane and extending along y.  Elastic scattering into a rod requires
#
#     k_f = k_i + G + q y_hat        with |k_f| = |k| = k
#
# so k_f,y = sqrt(k^2 - k_f,x^2 - k_f,z^2); a real root is the Bragg condition.
# A flat screen a distance L downstream maps k_f to
#
#     X = L k_f,x / k_f,z,  Y = L k_f,y / k_f,z
#
# with Y = 0 at the shadow edge, which is where the returned coordinates are
# referenced.  Rods with k_f,y < 0 are blocked by the sample and are dropped.

def reciprocal_basis(a_A, b_A, gamma_deg):
    """2-D reciprocal basis vectors (1/A, without 2*pi) for a surface mesh.

    Real-space mesh: a1 = (a, 0), a2 = b (cos gamma, sin gamma), both in the
    surface plane.  Returns ``(b1, b2)`` as length-2 arrays in the same plane.
    """
    g = np.deg2rad(float(gamma_deg))
    a1 = np.array([float(a_A), 0.0])
    a2 = np.array([float(b_A) * np.cos(g), float(b_A) * np.sin(g)])
    area = a1[0] * a2[1] - a1[1] * a2[0]
    if abs(area) < 1e-12:
        raise ValueError("degenerate surface mesh")
    twopi = 2.0 * np.pi
    b1 = twopi / area * np.array([a2[1], -a2[0]])
    b2 = twopi / area * np.array([-a1[1], a1[0]])
    return b1, b2


def simulate_pattern(a_A, b_A, gamma_deg, azimuth_deg, energy_keV,
                     theta_deg, camera_distance_mm, hk_max=6,
                     y_max_mm=None):
    """Kinematic RHEED pattern for a 2-D surface mesh.

    Returns a list of dicts, one per allowed reflection::

        {'h', 'k', 'x_mm', 'y_mm', 'radius_mm', 'specular'}

    ``x_mm``/``y_mm`` are screen coordinates relative to the point where the
    beam axis crosses the shadow edge: +x to the right, +y up the screen.
    ``radius_mm`` is the distance from that origin, which is what makes the
    Laue arcs; ``specular`` marks the (0,0) rod.

    The caller supplies pixel scale and origin, so this stays pure geometry.
    """
    k = ewald_radius(float(energy_keV) * 1000.0)
    th = np.deg2rad(float(theta_deg))
    b1, b2 = reciprocal_basis(a_A, b_A, gamma_deg)

    phi = np.deg2rad(float(azimuth_deg))
    rot = np.array([[np.cos(phi), -np.sin(phi)],
                    [np.sin(phi),  np.cos(phi)]])
    b1, b2 = rot @ b1, rot @ b2

    # k_i = k (0, -sin(theta), cos(theta)); only its in-plane components
    # shift the rods.  Its y component enters solely through |k_f| = k in the
    # Bragg condition below, so it is never needed on its own.
    kix, kiz = 0.0, k * np.cos(th)
    L = float(camera_distance_mm)
    n = int(hk_max)

    hs, ks = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1),
                         indexing='ij')
    hs, ks = hs.ravel(), ks.ravel()
    gx = hs * b1[0] + ks * b2[0]
    gz = hs * b1[1] + ks * b2[1]

    kfx = kix + gx
    kfz = kiz + gz
    rad2 = k * k - kfx ** 2 - kfz ** 2

    # Rod must be reachable (real k_f,y) and scattered downstream (k_f,z > 0)
    # or it never leaves toward the screen.
    ok = (rad2 >= 0) & (kfz > 1e-9)
    if not np.any(ok):
        return []
    hs, ks, kfx, kfz = hs[ok], ks[ok], kfx[ok], kfz[ok]
    kfy = np.sqrt(rad2[ok])

    x_mm = L * kfx / kfz
    y_mm = L * kfy / kfz
    r_mm = np.hypot(x_mm, y_mm)

    if y_max_mm is not None:
        keep = y_mm <= float(y_max_mm)
        hs, ks, x_mm, y_mm, r_mm = (v[keep] for v in (hs, ks, x_mm, y_mm, r_mm))

    out = [{'h': int(h), 'k': int(kk), 'x_mm': float(x), 'y_mm': float(y),
            'radius_mm': float(r), 'specular': (h == 0 and kk == 0)}
           for h, kk, x, y, r in zip(hs, ks, x_mm, y_mm, r_mm)]
    out.sort(key=lambda d: (abs(d['h']) + abs(d['k']), d['x_mm']))
    return out


def laue_radii_mm(pattern, tol_mm=0.5):
    """Distinct Laue-arc radii present in a simulated pattern.

    Reflections cluster onto a handful of radii; grouping them gives the arcs
    to draw as overlay circles.
    """
    if not pattern:
        return []
    r = np.sort(np.array([p['radius_mm'] for p in pattern]))
    groups, cur = [], [r[0]]
    for v in r[1:]:
        if v - cur[-1] <= float(tol_mm):
            cur.append(v)
        else:
            groups.append(float(np.mean(cur)))
            cur = [v]
    groups.append(float(np.mean(cur)))
    return [g for g in groups if g > tol_mm]
