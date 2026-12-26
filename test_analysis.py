"""Self-checks for vrheed_analysis.

Run with `python test_analysis.py` — no camera, no Qt, no OpenCV needed.
Every case has a known answer, so a failure means the physics changed.
Also collectable by pytest (``test_all_checks`` below); pytest is optional.
"""

import os
import sys
import time

# The analysis core works on small arrays, where multithreaded BLAS is pure
# overhead: on a loaded machine MKL/OpenBLAS thread spin-up turns a 15 ms
# bounded least-squares fit into seconds.  Pin to one thread *before* numpy
# is imported so the timing check below measures the algorithm, not the OS.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

import vrheed_analysis as va

_fails = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        _fails.append(name)


def close(a, b, rtol=1e-3):
    return np.isfinite(a) and np.isfinite(b) and abs(a - b) <= rtol * abs(b)


# --- electron optics -------------------------------------------------------

check("lambda(20 keV) = 0.0859 A", close(va.wavelength_A(20000), 0.0859, 2e-3),
      f"got {va.wavelength_A(20000):.5f}")
check("lambda(10 keV) = 0.1220 A", close(va.wavelength_A(10000), 0.12205, 2e-3),
      f"got {va.wavelength_A(10000):.5f}")
check("lambda decreases with energy",
      va.wavelength_A(30000) < va.wavelength_A(15000))

# --- spectrum / growth rate ------------------------------------------------

fs, dur, f0 = 30.0, 60.0, 0.37
t = np.arange(0, dur, 1 / fs)
y = 100 + 5 * np.sin(2 * np.pi * f0 * t) + 0.02 * t

f_hat, mag, freq = va.compute_growth_rate(y, times=t, fmin=0.05, fmax=2.0)
check("FFT recovers 0.37 Hz", close(f_hat, f0, 5e-3), f"got {f_hat:.4f}")
check("sub-bin refinement beats bin spacing",
      abs(f_hat - f0) < (freq[1] - freq[0]) * 0.5,
      f"err {abs(f_hat - f0):.5f} vs half-bin {(freq[1] - freq[0]) / 2:.5f}")

# Jittered / dropped frames must not move the answer much.
rng = np.random.default_rng(0)
t_j = np.sort(t + rng.normal(0, 0.004, t.size))
keep = rng.random(t_j.size) > 0.05
f_j, _, _ = va.compute_growth_rate(y[keep], times=t_j[keep], fmin=0.05, fmax=2.0)
check("jitter + 5% dropped frames still recovers f0", close(f_j, f0, 2e-2),
      f"got {f_j:.4f}")

# Band limits must be respected.
y2 = 100 + 5 * np.sin(2 * np.pi * 0.37 * t) + 20 * np.sin(2 * np.pi * 3.0 * t)
f_b, _, _ = va.compute_growth_rate(y2, times=t, fmin=0.05, fmax=1.0)
check("fmax excludes the out-of-band 3 Hz tone", close(f_b, f0, 1e-2),
      f"got {f_b:.4f}")

check("short trace returns no spectrum",
      va.compute_growth_rate(np.arange(5.0), fps=30.0)[1] is None)
check("flat trace does not crash",
      np.isfinite(va.compute_growth_rate(np.ones(600), fps=30.0)[0]))

# --- oscillation counting --------------------------------------------------

damped = 100 + 8 * np.exp(-t / 40.0) * np.sin(2 * np.pi * 0.25 * t)
st = va.oscillation_stats(t, damped, fmin=0.05, fmax=2.0)
check("oscillation counter finds ~15 peaks in 60 s at 0.25 Hz",
      st and 12 <= st['n_peaks'] <= 16, f"got {st.get('n_peaks')}")
check("counted period = 4.0 s", st and close(st['period_s'], 4.0, 2e-2),
      f"got {st.get('period_s', float('nan')):.3f}")
check("counted rate agrees with FFT", st and close(st['rate_hz'], 0.25, 2e-2))
check("damping detected as positive", st and st['damping'] > 0.02,
      f"got {st.get('damping', float('nan')):.3f}")
und = 100 + 8 * np.sin(2 * np.pi * 0.25 * t)
st_u = va.oscillation_stats(t, und, fmin=0.05, fmax=2.0)
check("undamped trace reports ~zero damping",
      st_u and abs(st_u['damping']) < 0.05,
      f"got {st_u.get('damping', float('nan')):.3f}")

# --- damped sine fit (third growth-rate method) -----------------------------

fit = va.damped_sine_fit(t, damped, fmin=0.05, fmax=2.0)
check("damped-sine fit recovers 0.25 Hz",
      fit and close(fit['rate_hz'], 0.25, 5e-3),
      f"got {fit.get('rate_hz', float('nan')):.5f}")
check("damped-sine fit recovers tau = 40 s",
      fit and close(fit['tau_s'], 40.0, 5e-2),
      f"got {fit.get('tau_s', float('nan')):.2f}")
check("damped-sine fit reports a small rate uncertainty",
      fit and 0 < fit['rate_err_hz'] < 0.01,
      f"got {fit.get('rate_err_hz', float('nan')):.6f}")
check("damped-sine fit is a good fit", fit and fit['r2'] > 0.99,
      f"R2={fit.get('r2', 0):.4f}")
check("damped-sine agrees with FFT and peak counting",
      fit and abs(fit['rate_hz'] - st['rate_hz']) < 0.01)
noisy_osc = damped + np.random.default_rng(3).normal(0, 1.0, t.size)
fitn = va.damped_sine_fit(t, noisy_osc, fmin=0.05, fmax=2.0)
check("damped-sine fit survives noise", fitn and close(fitn['rate_hz'], 0.25, 2e-2),
      f"got {fitn.get('rate_hz', float('nan')):.5f}")
short = t[:60]
check("too few periods -> no fit rather than a wrong one",
      va.damped_sine_fit(short, damped[:60], fmin=0.05, fmax=2.0) == {})

# --- long selection: 30 min at 30 fps = 54,000 points ------------------------
# This is the worst case the GUI hands to the fitter twice a second, so it
# must be both right and fast.  Decimation must not touch the FFT path.

t_long = np.arange(0, 1800.0, 1 / fs)
tau_long, f_long, amp_long = 400.0, 0.25, 8.0
long_tr = (100 + amp_long * np.exp(-t_long / tau_long)
           * np.sin(2 * np.pi * f_long * t_long) + 0.001 * t_long)
check("long trace has 54,000 samples", t_long.size == 54000)

t_start = time.perf_counter()
fit_l = va.damped_sine_fit(t_long, long_tr, fmin=0.05, fmax=2.0)
elapsed = time.perf_counter() - t_start
check("54k-point damped-sine fit recovers rate to 0.5%",
      fit_l and close(fit_l['rate_hz'], f_long, 5e-3),
      f"got {fit_l.get('rate_hz', float('nan')):.5f}")
check("54k-point damped-sine fit recovers tau = 400 s to 10%",
      fit_l and close(fit_l['tau_s'], tau_long, 1e-1),
      f"got {fit_l.get('tau_s', float('nan')):.1f}")
check("54k-point fit amplitude is corrected for block averaging",
      fit_l and close(fit_l['amplitude'], amp_long, 1e-2),
      f"got {fit_l.get('amplitude', float('nan')):.4f}")
check("54k-point damped-sine fit runs in under 0.5 s",
      elapsed < 0.5, f"took {elapsed * 1e3:.0f} ms")

# Peaks are counted while their prominence (2 * amplitude) exceeds 10 % of
# the trace span (~2 * amp_long), i.e. until amp has decayed by 10x:
# t_last = tau * ln(10), so n_peaks = t_last * f.
n_expected = tau_long * np.log(10.0) * f_long              # 230.3
t_start = time.perf_counter()
st_l = va.oscillation_stats(t_long, long_tr, fmin=0.05, fmax=2.0)
elapsed_st = time.perf_counter() - t_start
check("54k-point peak counter finds the analytic number of peaks (2%)",
      st_l and abs(st_l['n_peaks'] - n_expected) <= 0.02 * n_expected,
      f"got {st_l.get('n_peaks')} expected ~{n_expected:.0f}")
check("54k-point peak counter period = 4.0 s",
      st_l and close(st_l['period_s'], 1 / f_long, 5e-3),
      f"got {st_l.get('period_s', float('nan')):.4f}")
check("54k-point peak counter runs in under 0.5 s",
      elapsed_st < 0.5, f"took {elapsed_st * 1e3:.0f} ms")

# decimate_uniform itself: rate floor and no-op behaviour.
tu_l, vu_l, fs_l = va.resample_uniform(t_long, long_tr)
td, vd, fsd = va.decimate_uniform(tu_l, vu_l, fs_l, fmax=0.5)
check("decimation keeps fs >= 8*fmax", fsd >= 8 * 0.5 and vd.size < 10000,
      f"fs {fsd:.3f} Hz, {vd.size} points")
check("decimated grid is still uniform",
      np.allclose(np.diff(td), 1 / fsd))
check("decimation preserves the mean", close(vd.mean(), vu_l.mean(), 1e-6))
td2, vd2, fsd2 = va.decimate_uniform(tu_l, vu_l, fs_l, fmax=2.0)
check("fs = 30, fmax = 2 cannot be decimated (8*fmax > fs/2)",
      vd2.size == vu_l.size and fsd2 == fs_l)
tds, vds, fss = va.decimate_uniform(t, damped, fs, fmax=0.5)
check("short trace is returned untouched", vds.size == damped.size)
freq_l = va.compute_spectrum(long_tr, times=t_long)[0]
check("FFT resolution is untouched by decimation (1/T bins)",
      close(freq_l[1] - freq_l[0], 1.0 / 1800.0, 1e-3),
      f"bin {freq_l[1] - freq_l[0]:.6f} Hz")

# --- resampling edge cases ---------------------------------------------------

shuf = np.random.default_rng(2).permutation(t.size)
r_shuf = va.resample_uniform(t[shuf], damped[shuf])
check("unsorted timestamps give a monotonic grid",
      r_shuf is not None and np.all(np.diff(r_shuf[0]) > 0))
check("unsorted timestamps give the sorted trace back",
      r_shuf is not None and np.allclose(r_shuf[1], damped, atol=1e-9)
      and close(r_shuf[2], fs, 1e-9))

# --- profiles --------------------------------------------------------------

x = np.arange(200, dtype=float)
prof = 20 + 300 * np.exp(-0.5 * ((x - 87.3) / 6.0) ** 2)
fit = va.gaussian_fit(x, prof)
check("Gaussian fit centre = 87.3", fit and close(fit['center'], 87.3, 1e-3),
      f"got {fit['center']:.3f}")
check("Gaussian fit FWHM = 2.3548 sigma",
      fit and close(fit['fwhm'], 6.0 * va.FWHM_PER_SIGMA, 1e-3),
      f"got {fit['fwhm']:.3f}")

noisy = prof + np.random.default_rng(1).normal(0, 8, x.size)
m = va.profile_metrics(noisy, x)
check("noisy profile still fits a Gaussian", m and m['method'] == 'gaussian',
      f"method {m and m['method']}")
check("noisy centre within 0.5 px", m and abs(m['center'] - 87.3) < 0.5,
      f"got {m['center']:.3f}")

hm = va.fwhm_half_max(prof, x)
check("half-max FWHM agrees with the fit to 2%",
      hm and close(hm[0], fit['fwhm'], 2e-2), f"got {hm[0]:.3f}")
# A triangle of base half-width 30 crosses half maximum at +/-15, so the
# FWHM is exactly 30 and linear interpolation is exact on straight flanks.
tri = np.clip(1.0 - np.abs(x - 90.0) / 30.0, 0.0, None)
hm_t = va.fwhm_half_max(tri, x)
check("triangle profile FWHM is exactly half the base",
      hm_t and abs(hm_t[0] - 30.0) < 1e-9 and abs(hm_t[1] - 75.0) < 1e-9
      and abs(hm_t[2] - 105.0) < 1e-9,
      f"got {hm_t[0]:.6f} from {hm_t[1]:.3f} to {hm_t[2]:.3f}" if hm_t else "")
check("featureless profile yields no metrics",
      va.profile_metrics(np.full(50, 7.0)) is None)

# --- streak finding --------------------------------------------------------

streaks_x = np.arange(400, dtype=float)
sp = 61.5
prof3 = np.full(400, 10.0)
for n in (-2, -1, 0, 1, 2):
    prof3 += 200 * np.exp(-0.5 * ((streaks_x - (200 + n * sp)) / 5.0) ** 2)
found = va.find_streaks(prof3, streaks_x)
check("finds 5 streaks", len(found) == 5, f"got {len(found)}")
check("mean streak spacing = 61.5 px",
      close(va.mean_streak_spacing(found), sp, 5e-3),
      f"got {va.mean_streak_spacing(found):.3f}")
check("streak positions are sub-pixel",
      found and abs(found[2]['pos'] - 200.0) < 0.2,
      f"got {found[2]['pos']:.3f}" if found else "")
# Three streaks at a non-integer pitch: the count and the pitch to 0.05 px.
x3 = np.arange(320, dtype=float)
pitch = 60.3
prof_three = np.full(320, 10.0)
for c in (100.0, 100.0 + pitch, 100.0 + 2 * pitch):
    prof_three += 200 * np.exp(-0.5 * ((x3 - c) / 4.0) ** 2)
three = va.find_streaks(prof_three, x3)
check("three Gaussians -> three streaks", len(three) == 3, f"got {len(three)}")
check("streak positions land within 0.05 px",
      len(three) == 3 and all(
          abs(s['pos'] - c) < 0.05
          for s, c in zip(three, (100.0, 100.0 + pitch, 100.0 + 2 * pitch))),
      "  ".join(f"{s['pos']:.3f}" for s in three))
check("mean streak spacing recovers 60.3 px to 0.05 px",
      abs(va.mean_streak_spacing(three) - pitch) < 0.05,
      f"got {va.mean_streak_spacing(three):.4f}")
check("one streak has no spacing",
      not np.isfinite(va.mean_streak_spacing(three[:1])))

# --- lattice metrology -----------------------------------------------------

# 20 keV, L = 300 mm, 20 um pixels; a 3.905 A lattice (SrTiO3) should put the
# first-order streak at lambda*L/(a*p) pixels from the specular.
lam = va.wavelength_A(20000)
a_sto, L, pix = 3.905, 300.0, 0.020
dx_px = lam * L / (a_sto * pix)
a_back = va.spacing_to_lattice(dx_px, pix, L, 20.0)
check("spacing -> lattice round-trips (SrTiO3)", close(a_back, a_sto, 1e-6),
      f"got {a_back:.4f} A from {dx_px:.1f} px")
check("bigger separation means smaller lattice",
      va.spacing_to_lattice(2 * dx_px, pix, L, 20.0) < a_back)

K = va.calibration_constant(a_sto, dx_px)
check("calibration constant inverts",
      close(va.lattice_from_calibration(dx_px, K), a_sto, 1e-9))
# A film 1 % relaxed shows a 1 % smaller streak separation.
check("1% larger lattice -> +1.00% strain",
      close(va.strain_percent(
          va.lattice_from_calibration(dx_px / 1.01, K), a_sto), 1.0, 1e-6),
      f"got {va.strain_percent(va.lattice_from_calibration(dx_px / 1.01, K), a_sto):.4f}%")
check("zero strain against itself",
      abs(va.strain_percent(a_sto, a_sto)) < 1e-12)
check("bad input gives nan, not an exception",
      not np.isfinite(va.spacing_to_lattice(0, pix, L, 20.0)))

# --- coherence length -------------------------------------------------------

# Same lambda*L/x relation as the lattice spacing, so K converts widths too.
check("coherence length from calibration",
      close(va.coherence_length(dx_px, K=K), a_sto, 1e-9))
check("a narrower streak means a longer coherence length",
      va.coherence_length(dx_px / 2, K=K) > va.coherence_length(dx_px, K=K))
check("coherence length from geometry matches calibration",
      close(va.coherence_length(dx_px, pixel_mm=pix, camera_distance_mm=L,
                                energy_keV=20.0), a_sto, 1e-6))
check("coherence length without calibration or geometry is nan",
      not np.isfinite(va.coherence_length(10.0)))

# --- kinematic simulation --------------------------------------------------

b1, b2 = va.reciprocal_basis(4.0, 4.0, 90.0)
check("square mesh -> orthogonal reciprocal basis", abs(b1 @ b2) < 1e-9)
check("|b1| = 2pi/a", close(np.linalg.norm(b1), 2 * np.pi / 4.0, 1e-9))
b1h, b2h = va.reciprocal_basis(3.0, 3.0, 120.0)
check("hex mesh reciprocal angle = 60 deg",
      close(np.degrees(np.arccos(
          b1h @ b2h / (np.linalg.norm(b1h) * np.linalg.norm(b2h)))), 60.0, 1e-6))

pat = va.simulate_pattern(3.905, 3.905, 90.0, azimuth_deg=0.0,
                          energy_keV=20.0, theta_deg=2.0,
                          camera_distance_mm=300.0, hk_max=6)
check("simulation returns reflections", len(pat) > 5, f"got {len(pat)}")
spec = [p for p in pat if p['specular']]
check("specular rod is present", len(spec) == 1)
check("specular sits on the beam axis (x = 0)",
      spec and abs(spec[0]['x_mm']) < 1e-9)
check("specular height = L*tan(theta)",
      spec and close(spec[0]['y_mm'], 300.0 * np.tan(np.deg2rad(2.0)), 1e-6),
      f"got {spec[0]['y_mm']:.3f} mm")

first = sorted((p for p in pat if p['h'] == 1 and p['k'] == 0),
               key=lambda p: p['x_mm'])
check("(1,0) streak spacing matches lambda*L/a to 1%",
      first and close(abs(first[0]['x_mm']), lam * 300.0 / 3.905, 1e-2),
      f"got {abs(first[0]['x_mm']):.3f} mm, "
      f"expected {lam * 300.0 / 3.905:.3f} mm")
check("all reflections are above the shadow edge",
      all(p['y_mm'] >= -1e-9 for p in pat))
check("pattern is left-right symmetric at azimuth 0",
      close(sum(p['x_mm'] for p in pat), 0.0, 1e-6)
      or abs(sum(p['x_mm'] for p in pat)) < 1e-6)

pat90 = va.simulate_pattern(3.905, 5.5, 90.0, 90.0, 20.0, 2.0, 300.0, hk_max=6)
pat0 = va.simulate_pattern(3.905, 5.5, 90.0, 0.0, 20.0, 2.0, 300.0, hk_max=6)
w90 = max(abs(p['x_mm']) for p in pat90 if p['h'] or p['k'])
w0 = max(abs(p['x_mm']) for p in pat0 if p['h'] or p['k'])
check("rotating a rectangular mesh 90 deg changes the pattern",
      abs(w90 - w0) > 1e-6)
check("Laue arcs group into a few radii",
      1 <= len(va.laue_radii_mm(pat)) <= len(pat))

# --- ROI metrics -----------------------------------------------------------

patch = np.zeros((20, 40), dtype=np.float64)
patch[10, 30] = 100.0
rm = va.roi_metrics(patch)
check("centroid tracks a bright pixel",
      close(rm['cx'], 30.5 / 40, 1e-6) and close(rm['cy'], 10.5 / 20, 1e-6),
      f"cx={rm['cx']:.4f} cy={rm['cy']:.4f}")
check("ROI mean / max / min / sum", close(rm['mean'], 100 / 800, 1e-9)
      and rm['max'] == 100.0 and rm['min'] == 0.0 and rm['sum'] == 100.0)
check("ROI std dev", close(rm['std'], np.std(patch), 1e-12))
check("brightest-pixel position tracks the spike",
      close(rm['px'], 30.5 / 40, 1e-9) and close(rm['py'], 10.5 / 20, 1e-9),
      f"px={rm['px']:.4f} py={rm['py']:.4f}")
flat = va.roi_metrics(np.full((8, 8), 5.0))
check("flat ROI centroid falls at the centre",
      close(flat['cx'], 0.5, 1e-9) and close(flat['cy'], 0.5, 1e-9))
check("empty ROI returns None", va.roi_metrics(np.zeros((0, 5))) is None)

sat = np.full((10, 10), 255, dtype=np.uint8)
check("saturation = 100% when clipped", close(va.saturated_fraction(sat), 1.0))
sat[0, 0] = 0
check("saturation = 99% with one dark pixel",
      close(va.saturated_fraction(sat), 0.99, 1e-9))
# A 12-bit camera delivers 0-4095 in a uint16 container: without the real
# full scale every pixel looks far from saturation.
sat12 = np.full((10, 10), 1000, dtype=np.uint16)
sat12[:5, :5] = 4095
check("uint16 frame with explicit 12-bit max_value -> 25% saturated",
      close(va.saturated_fraction(sat12, max_value=4095), 0.25, 1e-9),
      f"got {va.saturated_fraction(sat12, max_value=4095):.3f}")
check("same frame against the uint16 default is 0% saturated",
      va.saturated_fraction(sat12) == 0.0)
check("empty frame is 0% saturated",
      va.saturated_fraction(np.zeros((0, 4), dtype=np.uint8)) == 0.0)


# --- MME shutter-cycle transients ----------------------------------------------
#
# Synthetic traces with known A (open), F (close) and G (consumption end),
# shaped like Fig. 3 of the Doolittle MME paper: a short rise to B, decay with
# wetting-layer undulations and droplet sag, then a recovery with a sharp knee
# into the dead-time plateau.

def mme_trace(t_open=10.0, ratio=1.8, t_closed=10.0, n_cycles=6, fs=30.0,
              noise=0.01, t_lead=3.0, seed=0, drift=0.0):
    t_cons = (ratio - 1.0) * t_open
    period = t_open + t_closed
    t = np.arange(0.0, t_lead + n_cycles * period + 2.0, 1.0 / fs)
    y = np.ones_like(t)
    hi, lo, bump, rise, tau = 1.0, 0.35, 0.08, 0.15, 1.0
    top = hi + bump
    truth = []
    for k in range(n_cycles):
        a = t_lead + k * period
        f, g = a + t_open, a + t_open + t_cons
        truth.append((a, f, g))
        m = (t >= a) & (t < f)
        u = t[m] - a
        dec = (lo + (top - lo) * np.exp(-(u - rise) / tau)
               - 0.05 * (u - rise) / t_open
               + 0.03 * np.sin(2 * np.pi * (u - rise) / 0.55) * np.exp(-(u - rise) / 1.5))
        y[m] = np.where(u < rise, hi + bump * np.sin(0.5 * np.pi * u / rise), dec)
        y_f = (lo + (top - lo) * np.exp(-(t_open - rise) / tau)
               - 0.05 * (t_open - rise) / t_open)
        m = (t >= f) & (t < g)
        v = (t[m] - f) / t_cons
        r = 0.8 * v + 0.2 * (1 - np.exp(-5 * v)) / (1 - np.exp(-5))
        y[m] = y_f + (hi - y_f) * r
    y = y * (1.0 + drift * t / t[-1])
    y = y + np.random.default_rng(seed).normal(0, noise * (hi - lo), y.size)
    return t, y, truth


# Smoothed derivative of a sine is the cosine, with no phase lag.
ts = np.arange(0, 20, 1 / 30.0)
sd = va.smooth_derivative(ts, np.sin(2 * np.pi * 0.2 * ts), window_s=0.3)
inner = slice(30, -30)
check("smoothed dI/dt of sin is 2*pi*f*cos",
      sd is not None and np.allclose(sd[2][inner],
                                     2 * np.pi * 0.2 * np.cos(2 * np.pi * 0.2 * sd[0][inner]),
                                     atol=0.01))
check("effective smoothing window reported (odd samples)",
      sd is not None and close(sd[4], 9 / 30.0, 1e-9), f"{sd[4] if sd else None}")

th = np.linspace(0, 10, 501)
yh = np.where(th < 4.0, 1.0 + 0.5 * (th - 4.0), 1.0) + \
    np.random.default_rng(1).normal(0, 0.01, th.size)
hf = va.hinge_fit(th, yh)
check("hinge fit finds a knee at 4.00 s",
      hf is not None and abs(hf['t'] - 4.0) < 0.05 and hf['t_err'] < 0.05,
      f"{hf['t']:.3f} ± {hf['t_err']:.3f}" if hf else "None")
check("hinge fit slopes", hf is not None and close(hf['slope_left'], 0.5, 0.05)
      and abs(hf['slope_right']) < 0.02)


def mme_check(name, kw, open_s=None, smooth=0.3, tol=0.02, min_n=5):
    t, y, truth = mme_trace(**kw)
    r = va.mme_cycles(t, y, smooth_s=smooth, open_s=open_s)
    want = kw.get('ratio', 1.8)
    got = r.get('ratio_mean', float('nan')) if r else float('nan')
    check(f"MME {name}: III/V within {tol * 100:.0f}% of {want}",
          bool(r) and r['n'] >= min_n and abs(got - want) <= tol * want,
          f"n={r.get('n') if r else 0} ratio={got:.4f}")
    return r, truth


r, truth = mme_check("ratio 1.8, A detected", {})
c = r['cycles'][0]
a0, f0_, g0 = min(truth, key=lambda x: abs(x[1] - c['F']))
check("MME points within 0.1 s of truth",
      abs(c['A'] - a0) < 0.1 and abs(c['F'] - f0_) < 0.1 and abs(c['G'] - g0) < 0.1,
      f"dA={c['A'] - a0:+.3f} dF={c['F'] - f0_:+.3f} dG={c['G'] - g0:+.3f}")
check("MME B follows A", c['B'] > c['A'] and c['B'] - c['A'] < 0.4)
check("MME dead time ~2 s", abs(r['t_dead_mean'] - 2.0) < 0.15, f"{r['t_dead_mean']:.3f}")
check("MME ratio carries a fit uncertainty",
      np.isfinite(c['ratio_err']) and 0 < c['ratio_err'] < 0.05)
mme_check("ratio 1.8, recipe open time", {}, open_s=10.0, tol=0.01, min_n=6)
mme_check("ratio 1.3", {'ratio': 1.3})
mme_check("0.8 s open (Table 1)", {'ratio': 2.0, 't_open': 0.8, 't_closed': 2.8},
          smooth=0.1, tol=0.03)
mme_check("noise 3%", {'noise': 0.03}, tol=0.02, min_n=4)


def paper_trace(t_open=10.0, ratio=1.8, t_closed=10.0, n_cycles=6, fs=30.0,
                noise=0.005, t_lead=3.0, seed=0, w=0.35):
    """Transient shaped like Fig. 3 of the Doolittle MME paper (ACS AMI 2020).

    Open: a ~0.1 s spike A->B, a fast drop with a shoulder (C), a step (D->E)
    and a slow sag to F.  Closed: a slow, droplet-limited rise, then a steep
    sigmoidal bilayer rise ending in a smooth shoulder at G, then a plateau
    that keeps creeping up through the dead time.  Truth G is the knee where
    the tangent at the steepest point meets the top of the sigmoid.
    """
    t_cons = (ratio - 1.0) * t_open
    period = t_open + t_closed
    t = np.arange(0.0, t_lead + n_cycles * period + 4.0, 1.0 / fs)
    y = np.zeros_like(t)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))

    def opened(u):
        return (0.08 + 0.23 * np.exp(-u / 0.12) * (1 - np.exp(-u / 0.03))
                + 0.48 * (1 - sig((u - 0.7) / 0.08)) + 0.07 * (1 - sig((u - 1.5) / 0.05))
                + 0.13 * (1 - u / t_open) - 0.08 * u / t_open)

    def closed(v):
        vv = np.clip(v / t_cons, 0, 1)
        return (0.03 * vv + 0.12 * vv ** 3 + 0.55 * sig((v - t_cons + 2 * w) / w)
                + 0.08 * (1 - np.exp(-np.clip(v - t_cons, 0, None) / 1.5)))

    truth = []
    for k in range(n_cycles + 1):
        a = t_lead + k * period
        f = a + t_open
        if k < n_cycles:
            truth.append((a, f, f + t_cons))
        m = (t >= a) & (t < f)
        y[m] = opened(t[m] - a)
        m = (t >= f) & (t < f + t_closed)
        y[m] = closed(t[m] - f)
    m = t < t_lead
    y[m] = closed(t[m] - t_lead + t_closed)
    y = y / y.max() + np.random.default_rng(seed).normal(0, noise, t.size)
    return t, y, truth


def paper_check(name, kw, open_s=None, tol=0.03, min_n=5, g_tol=0.25, f_tol=0.25):
    t, y, truth = paper_trace(**kw)
    r = va.mme_cycles(t, y, open_s=open_s)
    want = kw.get('ratio', 1.8)
    got = r.get('ratio_mean', float('nan')) if r else float('nan')
    n = r.get('n', 0) if r else 0
    check(f"MME Fig.3 shape, {name}: III/V within {tol * 100:.0f}% of {want}",
          n >= min_n and abs(got - want) <= tol * want, f"n={n} ratio={got:.4f}")
    good = [c for c in (r.get('cycles', []) if r else []) if np.isfinite(c['ratio'])]
    dF = [c['F'] - min(truth, key=lambda x: abs(x[1] - c['F']))[1] for c in good]
    dG = [c['G'] - min(truth, key=lambda x: abs(x[1] - c['F']))[2] for c in good]
    # Each point within the tolerance, or within 3 sigma of its own error:
    # a point the fit could not pin down must at least say so.
    okF = all(abs(e) < max(f_tol, 3 * c['F_err']) for e, c in zip(dF, good))
    okG = all(abs(e) < max(g_tol, 3 * c['G_err']) for e, c in zip(dG, good))
    check(f"MME Fig.3 shape, {name}: F within {f_tol} s, G within {g_tol} s (or 3 sigma)",
          bool(good) and okF and okG,
          f"dF {min(dF, default=0):+.2f}..{max(dF, default=0):+.2f} "
          f"dG {min(dG, default=0):+.2f}..{max(dG, default=0):+.2f}")


# The shape of Fig. 3: F is a gentle kink between a slow sag and a slow
# start of the recovery, G a smooth shoulder before a creeping plateau.
paper_check("A detected", {})
paper_check("recipe open time", {}, open_s=10.0, tol=0.015, min_n=6, f_tol=0.05)
paper_check("noise 1.5%", {'noise': 0.015}, min_n=5)
paper_check("noise 3%, recipe", {'noise': 0.03}, open_s=10.0, tol=0.02, min_n=4, f_tol=0.1)
paper_check("broad shoulder", {'w': 0.6}, tol=0.03, min_n=5)
paper_check("5 s open", {'t_open': 5.0, 't_closed': 6.0}, tol=0.05, min_n=5)
paper_check("III/V 1.5, recipe", {'ratio': 1.5}, open_s=10.0, tol=0.04, min_n=6, g_tol=0.45)
paper_check("10 fps, recipe", {'fs': 10.0}, open_s=10.0, tol=0.015, min_n=6, f_tol=0.1)

# A wrong recipe open time must be refuted by the trace as a whole, even when
# each cycle's F alone is too uncertain to refute it.
for kw, op in (({'noise': 0.03}, 9.0), ({'noise': 0.03}, 11.0), ({}, 10.4), ({}, 9.6)):
    t, y, _ = paper_trace(**kw)
    r = va.mme_cycles(t, y, open_s=op)
    check(f"MME Fig.3 shape, wrong recipe {op} s ({kw or 'low noise'}) is rejected",
          r and r['n'] == 0 and all('recipe open time does not match' in c['note']
                                    for c in r['cycles']),
          f"n={r.get('n')} ratio={r.get('ratio_mean')}")
t, y, _ = paper_trace(noise=0.03)
r = va.mme_cycles(t, y, open_s=10.0)
check("MME correct recipe is confirmed by the trace (offset < 0.25 s)",
      abs(r['recipe_offset_s']) < 0.25, f"{r['recipe_offset_s']:+.3f} s")
mme_check("baseline drift 20%", {'drift': 0.2}, tol=0.02)

# Flat-bottomed trough, no B bump, linear recovery: the minimum of the trace
# is anywhere on the floor, so F must come from the recovery onset.
tf = np.arange(0.0, 105.0, 1 / 30.0)
yf = np.full_like(tf, 100.0)
for k in range(5):
    a = 3.0 + 20.0 * k
    m = (tf >= a) & (tf < a + 10.0)
    yf[m] = 40.0 + 60.0 * np.exp(-(tf[m] - a))
    m = (tf >= a + 10.0) & (tf < a + 18.0)
    yf[m] = 40.0 + 60.0 * (tf[m] - a - 10.0) / 8.0
yf += np.random.default_rng(2).normal(0, 0.5, tf.size)
rf = va.mme_cycles(tf, yf, smooth_s=0.3)
check("MME flat trough, no bump: III/V within 1% of 1.8",
      rf and rf['n'] >= 4 and abs(rf['ratio_mean'] - 1.8) < 0.018,
      f"n={rf.get('n')} ratio={rf.get('ratio_mean'):.4f}")
check("MME flat trough: F within 0.1 s of shutter close",
      rf and all(abs((c['F'] - 3.0) % 20.0 - 10.0) < 0.1 for c in rf['cycles']),
      str([round(c['F'], 3) for c in rf.get('cycles', [])]))

# Smoothing only finds the cycles; it must not move the answer.
t, y, _ = mme_trace()
rs = [va.mme_cycles(t, y, smooth_s=sm)['ratio_mean'] for sm in (0.1, 0.3, 0.6, 1.0)]
check("MME ratio stable across smoothing 0.1-1.0 s",
      np.all(np.isfinite(rs)) and np.ptp(rs) < 0.01, str(np.round(rs, 4)))

# Things that must give NaN / nothing, never a confident number.
t, y, _ = mme_trace(ratio=1.999)              # no dead time between cycles
r = va.mme_cycles(t, y, smooth_s=0.3)
check("MME without dead time leaves inner cycles unresolved",
      r and r['n_rejected'] >= 4 and r['n'] <= 1, f"n={r.get('n')} rej={r.get('n_rejected')}")
t, y, _ = mme_trace(ratio=2.0, t_open=0.4, t_closed=2.4)
r = va.mme_cycles(t, y, smooth_s=0.1)
check("MME 0.4 s open at 30 fps is not passed off as a measurement",
      not r or r['n'] == 0, f"n={r.get('n') if r else 0}")
t, y, truth = mme_trace()
m = (t > truth[1][0] + 5.0) & (t < truth[2][2] - 3.0)    # mid-open to mid-recovery
r = va.mme_cycles(t[m], y[m], smooth_s=0.3)
check("MME selection cut mid-cycle yields no complete cycle",
      not r or r['n'] == 0, f"n={r.get('n') if r else 0}")
t, y, _ = mme_trace()
r = va.mme_cycles(t, y + 1e6, smooth_s=0.3)
check("MME unaffected by a large constant offset (1e6)",
      r and r['n'] >= 5 and abs(r['ratio_mean'] - 1.8) < 0.036,
      f"n={r.get('n') if r else 0} ratio={r.get('ratio_mean') if r else None}")
for bad in (0.05, 15.0):
    r = va.mme_cycles(t, y, smooth_s=0.3, open_s=bad)
    check(f"MME flags a recipe open time of {bad} s that the trace contradicts",
          not r or r['n'] == 0, f"n={r.get('n') if r else 0}")
check("MME on a flat trace returns nothing",
      va.mme_cycles(np.arange(300) / 30.0, np.ones(300)) == {})
check("MME on too-short input returns nothing",
      va.mme_cycles([0, 1, 2], [1, 2, 3]) == {})


# --- Ga desorption & Arrhenius substrate-temperature thermometry -----------

# Arrhenius round-trip and literature benchmarks (Heying 2000 & Brown 2006).
for tc_test in (660.0, 681.0, 700.0, 720.0, 745.0, 770.0):
    r_test = va.arrhenius_rate(tc_test)
    tc_back = va.arrhenius_temp_C(r_test)
    check(f"Arrhenius rate <-> T round-trips at {tc_test:.0f} C",
          close(tc_back, tc_test, 1e-9), f"got {tc_back:.6f} C")

# Brown 2006 thesis pp. 21-24 benchmark points off the Heying/Speck droplet
# boundary (2.2e15 nm/min * exp(-2.832 eV / k_B T)):
#   678 C -> 2.2 nm/min,  681 C -> 2.43 nm/min (at GaN c/2 = 2.593 A).
f_678_nm = va.arrhenius_rate(678.0) * va.GAN_ML_A * 6.0
f_681_nm = va.arrhenius_rate(681.0) * va.GAN_ML_A * 6.0
check("Heying/Speck preset gives ~2.2 nm/min at 678 C (Brown Fig. 2-2)",
      abs(f_678_nm - 2.20) < 0.06, f"got {f_678_nm:.3f} nm/min")
check("Heying/Speck preset gives ~2.43 nm/min at 681 C (Brown Fig. 2-3)",
      abs(f_681_nm - 2.43) < 0.05, f"got {f_681_nm:.3f} nm/min")

# Brown, Koblmuller & Speck JAP 99, 074902 (2006) 1.0 ML boundary:
# 4.36e11 ML/s * exp(-2.430 eV / k_B T).
p_b1 = va.GA_DESORB_PRESET_MAP['brown_1ml']
r_b700 = va.arrhenius_rate(700.0, ea_eV=p_b1['ea_eV'],
                           tref_C=p_b1['tref_C'], rref_mls=p_b1['rref_mls'])
r_b700_lit = 4.36e11 * np.exp(-2.430 / (va.KB_EV_PER_K * (700.0 + 273.15)))
check("Brown 1.0 ML preset matches 4.36e11 * exp(-2.43 eV / kT) at 700 C",
      close(r_b700, r_b700_lit, 2e-3), f"got {r_b700:.5f} vs {r_b700_lit:.5f}")

# Analytic temperature error propagation vs finite difference.
r0 = va.arrhenius_rate(725.0)
dr = 0.03 * r0
tc0, terr0 = va.arrhenius_temp_with_err(r0, dr)
fd_err = 0.5 * abs(va.arrhenius_temp_C(r0 + dr) - va.arrhenius_temp_C(r0 - dr))
check("Arrhenius 1-sigma T error matches finite difference (<1%)",
      close(terr0, fd_err, 1e-2) and terr0 < 1.2,
      f"analytic {terr0:.4f} C vs fd {fd_err:.4f} C")

# Chamber calibration helper.
cal_direct = va.calibrate_arrhenius_ref(660.0, 0.1234)
check("direct T_ref calibration anchors exact temperature",
      cal_direct == (660.0, 0.1234)
      and close(va.arrhenius_temp_C(0.1234, tref_C=cal_direct[0],
                                    rref_mls=cal_direct[1]), 660.0, 1e-9))
cal_proj = va.calibrate_arrhenius_ref(705.0, 0.410, ea_eV=2.832,
                                      target_tref_C=720.0)
check("projected T_ref calibration round-trips calibration point",
      cal_proj is not None
      and close(va.arrhenius_temp_C(0.410, ea_eV=2.832,
                                    tref_C=cal_proj[0], rref_mls=cal_proj[1]),
                705.0, 1e-9))
check("bad Arrhenius inputs return NaN, not exceptions",
      not np.isfinite(va.arrhenius_rate(-500.0))
      and not np.isfinite(va.arrhenius_temp_C(-1.0))
      and va.calibrate_arrhenius_ref(700.0, 0.0) is None)

# Shutter open-time parser.
check("parse_open_times handles empty / detect / single / stepped",
      va.parse_open_times("") is None
      and va.parse_open_times("detect") is None
      and va.parse_open_times(0) is None
      and va.parse_open_times("20") == 20.0
      and va.parse_open_times("10, 20, 30") == [10.0, 20.0, 30.0])
try:
    va.parse_open_times("10, -5")
    check("parse_open_times rejects negative stepped time", False)
except ValueError:
    check("parse_open_times rejects negative stepped time", True)


def ga_desorb_trace(temps_C=(725.0, 725.0, 725.0, 725.0),
                    t_opens=15.0, flux_ga_mls=1.05, t_dead=6.0,
                    tau_bl_s=5.0, tau_extra_s=0.0, biosc=True, sag=0.0,
                    fs=30.0, noise=0.008, t_lead=4.0, seed=7,
                    ea_eV=2.832, tref_C=720.0, rref_mls=0.5989,
                    flux_n_mls=0.0):
    """Synthetic vacuum or active-N Ga adsorption/desorption RHEED trace (Yu
    Fig. 2.9 & Brown Fig. 2-5a): bare plateau -> A drop with 1.0 ML adsorption
    bounce -> droplet floor [-> F sag turnaround] -> D droplet depletion ->
    bilayer recovery with optional 1.0 ML bioscillation dip -> G bare plateau.
    """
    n_p = len(temps_C)
    opens = ([float(t_opens)] * n_p
             if isinstance(t_opens, (int, float)) else [float(v) for v in t_opens])
    events = []
    cur = float(t_lead)
    for tc, top in zip(temps_C, opens):
        r_des = va.arrhenius_rate(tc, ea_eV=ea_eV, tref_C=tref_C, rref_mls=rref_mls)
        r_sink = float(flux_n_mls) + r_des
        t_des = (flux_ga_mls / r_sink - 1.0) * top + tau_extra_s
        tbl = min(float(tau_bl_s), 0.85 * t_des)
        tdrop = max(0.0, t_des - tbl)
        a = cur
        f = a + top
        d_pt = f + tdrop
        g = f + t_des
        events.append((a, f, d_pt, g, r_des, tc))
        cur = g + t_dead

    t = np.arange(0.0, cur + 2.0, 1.0 / fs)
    y = np.ones_like(t)
    hi, fl = 1.0, 0.20
    for a, f, d_pt, g, _rd, _tc in events:
        top = f - a
        t1 = min(1.8, 0.45 * top)
        # Stage 1 (A -> A + t1): bilayer adsorption with a 1.0 ML hump.
        m1 = (t >= a) & (t < a + t1)
        u = (t[m1] - a) / max(t1, 1e-6)
        ad_osc = 0.16 * np.sin(2.0 * np.pi * u) * np.exp(-1.5 * u) if biosc else 0.0
        y[m1] = hi - (hi - fl) * u - ad_osc
        # Stage 2 (A + t1 -> F): droplet accumulation floor (optional sag).
        m2 = (t >= a + t1) & (t < f)
        if np.any(m2):
            u2 = (t[m2] - (a + t1)) / max(top - t1, 1e-6)
            y[m2] = fl - sag * u2
        # Stage 3 (F -> D): droplet evaporation shelf.
        if d_pt > f + 1e-6:
            m3 = (t >= f) & (t < d_pt)
            u3 = (t[m3] - f) / (d_pt - f)
            y[m3] = (fl - sag) + sag * u3
        # Stage 4 (D -> G): 2.4 ML bilayer desorption with optional 1.0 ML
        # bioscillation peak (0.32 of tau_BL) and 0.5 ML dip (0.52 of tau_BL),
        # followed by a straight PM-monolayer rise into the bare plateau G.
        m4 = (t >= d_pt) & (t < g)
        if np.any(m4):
            v = (t[m4] - d_pt) / max(g - d_pt, 1e-6)
            if biosc:
                # Piecewise smooth bioscillation: rise to 0.58 at v=0.30, dip
                # to 0.34 at v=0.50, then linear climb 0.34 -> 1.00 at v=1.0.
                y4 = np.where(
                    v < 0.30, fl + (0.58 - fl) * (v / 0.30),
                    np.where(v < 0.50,
                             0.58 - (0.58 - 0.34) * ((v - 0.30) / 0.20),
                             0.34 + (hi - 0.34) * ((v - 0.50) / 0.50)))
            else:
                y4 = fl + (hi - fl) * v
            y[m4] = y4

    y = y + np.random.default_rng(seed).normal(0.0, noise * (hi - fl), y.size)
    return t, y, events


# 1. Repeated droplet pulses with bioscillations and recipe open time.
td1, yd1, ev1 = ga_desorb_trace(temps_C=[724.0] * 4, t_opens=15.0,
                                flux_ga_mls=1.05, biosc=True, noise=0.01)
rd1 = va.ga_desorption_pulses(td1, yd1, flux_ga_mls=1.05, open_s=15.0)
check("Ga desorb (bioscillation + droplets, recipe open): 4 pulses, no split",
      bool(rd1) and rd1['n'] == 4 and len(rd1['pulses']) == 4,
      f"n={rd1.get('n')} len={len(rd1.get('pulses', []))}")
check("Ga desorb recovers T_sub = 724.0 C within 0.8 C",
      bool(rd1) and abs(rd1['headline_temp_C'] - 724.0) < 0.8,
      f"got {rd1.get('headline_temp_C', float('nan')):.2f} C")
p0 = rd1['pulses'][0]
a_t, f_t, d_t, g_t, r_true, _ = ev1[0]
check("Ga desorb locates A, F, D, G within 0.18 s of truth",
      abs(p0['A'] - a_t) < 0.12 and abs(p0['F'] - f_t) < 0.12
      and abs(p0['D'] - d_t) < 0.18 and abs(p0['G'] - g_t) < 0.15,
      f"dA={p0['A'] - a_t:+.3f} dF={p0['F'] - f_t:+.3f} "
      f"dD={p0['D'] - d_t:+.3f} dG={p0['G'] - g_t:+.3f}")
check("Ga desorb classifies pulse as droplet regime with t_drop > 0",
      p0['regime'] == 'droplet' and p0['t_drop'] > 2.0 and p0['t_bilayer'] > 2.0,
      f"regime={p0['regime']} drop={p0['t_drop']:.2f}s BL={p0['t_bilayer']:.2f}s")
check("Ga desorb carries finite 1-sigma T_sub uncertainty (< 2 C)",
      np.isfinite(p0['temp_err_C']) and 0.0 < p0['temp_err_C'] < 2.0,
      f"±{p0['temp_err_C']:.3f} C")

# Smoothing invariance across 0.15 - 0.90 s.
t_sm = [va.ga_desorption_pulses(td1, yd1, flux_ga_mls=1.05, open_s=15.0,
                                smooth_s=sm)['headline_temp_C']
        for sm in (0.15, 0.30, 0.60, 0.90)]
check("Ga desorb T_sub invariant across smoothing 0.15-0.90 s (< 0.4 C)",
      np.all(np.isfinite(t_sm)) and np.ptp(t_sm) < 0.4,
      str(np.round(t_sm, 2)))

# Noise 2.5% test.
td_n, yd_n, _ = ga_desorb_trace(temps_C=[724.0] * 5, t_opens=15.0,
                                flux_ga_mls=1.05, biosc=True, noise=0.025, seed=11)
rd_n = va.ga_desorption_pulses(td_n, yd_n, flux_ga_mls=1.05, open_s=15.0)
check("Ga desorb survives 2.5% noise within 1.2 C",
      bool(rd_n) and rd_n['n'] >= 4 and abs(rd_n['headline_temp_C'] - 724.0) < 1.2,
      f"n={rd_n.get('n')} T={rd_n.get('headline_temp_C', float('nan')):.2f} C")

# 2. Stepped-t_open calibration (10, 20, 30 s) with a slow +7.0 s PM-bilayer
# tail: naive whole-pulse mass balance is biased low by ~5 C, whereas the
# automatic dt_des/dt_open slope fit cancels the tail and recovers 718.0 C!
td_st, yd_st, _ = ga_desorb_trace(
    temps_C=[718.0, 718.0, 718.0], t_opens=[10.0, 20.0, 30.0],
    flux_ga_mls=1.00, tau_bl_s=10.0, tau_extra_s=7.0, biosc=True, noise=0.008)
rd_st = va.ga_desorption_pulses(
    td_st, yd_st, flux_ga_mls=1.00, open_s="10, 20, 30")
check("Stepped t_open triggers automatic slope_fit headline",
      bool(rd_st) and rd_st['headline_method'] == 'slope_fit'
      and rd_st['slope_fit'] is not None and rd_st['slope_fit']['r2'] > 0.995,
      f"method={rd_st.get('headline_method')} "
      f"R2={rd_st.get('slope_fit', {}).get('r2')}")
check("Stepped t_open slope fit cancels +7 s bilayer tail (within 0.8 C of 718 C)",
      bool(rd_st) and abs(rd_st['headline_temp_C'] - 718.0) < 0.8
      and abs(rd_st['temp_mean_C'] - 718.0) > 2.5,
      f"slope T={rd_st.get('headline_temp_C', float('nan')):.2f} C vs "
      f"uncorrected pulse mean {rd_st.get('temp_mean_C', float('nan')):.2f} C")

# 3. Temperature-step tracking across pulses (712 -> 724 -> 736 C, Yu Fig. 2.14).
want_ts = [712.0, 724.0, 736.0]
td_ts, yd_ts, _ = ga_desorb_trace(
    temps_C=want_ts, t_opens=16.0, flux_ga_mls=1.35, biosc=True, noise=0.008)
rd_ts = va.ga_desorption_pulses(td_ts, yd_ts, flux_ga_mls=1.35, open_s=16.0)
got_ts = [p['temp_C'] for p in rd_ts.get('pulses', [])]
check("Per-pulse T_sub tracks a 712 -> 724 -> 736 C temperature ramp (< 1 C each)",
      len(got_ts) == 3 and all(abs(g - w) < 1.0 for g, w in zip(got_ts, want_ts)),
      str(np.round(got_ts, 2)))

# 4. Intrinsic 2.4 ML bilayer clearing-time mode (no Phi_Ga needed, open_s=None).
pb = va.GA_DESORB_PRESET_MAP['brown_bilayer']
tau_true_728 = pb['theta_ml'] / va.arrhenius_rate(
    728.0, ea_eV=pb['ea_eV'], tref_C=pb['tref_C'], rref_mls=pb['rref_mls'])
# Build a trace whose bilayer clearing stage D -> G has exact duration tau_true_728.
td_bl, yd_bl, _ = ga_desorb_trace(
    temps_C=[724.0, 724.0, 724.0], t_opens=14.0, flux_ga_mls=1.05,
    tau_bl_s=tau_true_728, tau_extra_s=18.0, biosc=True, noise=0.008)
rd_bl = va.ga_desorption_pulses(
    td_bl, yd_bl, flux_ga_mls=None, open_s=None, mode='bilayer',
    theta_bl_ml=pb['theta_ml'], ea_eV=pb['ea_eV'],
    tref_C=pb['tref_C'], rref_mls=pb['rref_mls'])
check("Bilayer clearing-time mode recovers 728.0 C without Phi_Ga or open_s",
      bool(rd_bl) and rd_bl['n'] == 3
      and abs(rd_bl['headline_temp_C'] - 728.0) < 1.0,
      f"T={rd_bl.get('headline_temp_C', float('nan')):.2f} C "
      f"(tau_BL={rd_bl.get('t_bilayer_mean', float('nan')):.2f}s vs {tau_true_728:.2f}s)")

# 5. Sagging droplet trough in detect mode (open_s=None, Yu Fig. 2.9 sag).
td_sg, yd_sg, ev_sg = ga_desorb_trace(
    temps_C=[722.0, 722.0, 722.0], t_opens=16.0, flux_ga_mls=1.00,
    tau_bl_s=4.5, biosc=False, sag=0.10, noise=0.005)
rd_sg = va.ga_desorption_pulses(td_sg, yd_sg, flux_ga_mls=1.00, open_s=None)
check("Sagging droplet floor in detect mode separates F from D and recovers 722 C",
      bool(rd_sg) and rd_sg['n'] == 3
      and all(p['regime'] == 'droplet' for p in rd_sg['pulses'])
      and abs(rd_sg['headline_temp_C'] - 722.0) < 1.5,
      f"T={rd_sg.get('headline_temp_C', float('nan')):.2f} C "
      f"open={rd_sg.get('t_open_mean', float('nan')):.2f}s")

# 6. Failure modes must yield n=0 / NaN, never a guessed temperature.
rd_bad_open = va.ga_desorption_pulses(td1, yd1, flux_ga_mls=1.05, open_s=45.0)
check("Ga desorb rejects a recipe open time longer than the pulse",
      bool(rd_bad_open) and rd_bad_open['n'] == 0,
      f"n={rd_bad_open.get('n')}")
rd_no_flux = va.ga_desorption_pulses(td1, yd1, flux_ga_mls=0.0, open_s=15.0)
check("III desorb in flux mode with zero Ga & Al flux reports unresolved, not a number",
      bool(rd_no_flux) and rd_no_flux['n'] == 0
      and 'Ga or Al flux' in rd_no_flux['pulses'][0]['note'])
cut_mask = (td1 > ev1[0][0] + 3.0) & (td1 < ev1[0][3] - 2.0)
rd_cut = va.ga_desorption_pulses(td1[cut_mask], yd1[cut_mask],
                                 flux_ga_mls=1.05, open_s=15.0)
check("Ga desorb selection cut mid-pulse yields no complete pulse",
      not rd_cut or rd_cut['n'] == 0)

# 7. Unified MME III/N + Ga/Al shutter-coupled desorption thermometry.
#    During live GaN MME (active-N plasma ON, Phi_N = 0.50 ML/s), excess Ga is
#    consumed by both GaN incorporation (Phi_N) and thermal Ga desorption
#    (Phi_des(T)).  With A -> B N-displacement bump from mme_trace:
r_des_725 = va.arrhenius_rate(725.0)
ratio_app_gan = 1.80 / (0.50 + r_des_725)
tm_gan, ym_gan, _ = mme_trace(
    t_open=10.0, ratio=ratio_app_gan,
    t_closed=(ratio_app_gan - 1.0) * 10.0 + 5.0,
    n_cycles=5, noise=0.006, seed=19)
rd_mme_gan = va.ga_desorption_pulses(
    tm_gan, ym_gan, flux_ga_mls=1.80, flux_n_mls=0.50, open_s=10.0)
check("Live GaN MME thermometry recovers T_sub = 725.0 C within 0.8 C",
      bool(rd_mme_gan) and rd_mme_gan['n'] == 5
      and abs(rd_mme_gan['headline_temp_C'] - 725.0) < 0.8,
      f"n={rd_mme_gan.get('n')} T={rd_mme_gan.get('headline_temp_C', float('nan')):.2f} C")
check("Live GaN MME reports both true supplied III/N (3.60) and apparent III/V",
      bool(rd_mme_gan)
      and close(rd_mme_gan['iiiv_true_mean'], 3.60, 1e-4)
      and abs(rd_mme_gan['iiiv_apparent_mean'] - ratio_app_gan) < 0.02
      and abs(rd_mme_gan['desorbed_frac_mean']
              - r_des_725 / (0.50 + r_des_725)) < 0.02,
      f"true={rd_mme_gan.get('iiiv_true_mean'):.3f} "
      f"app={rd_mme_gan.get('iiiv_apparent_mean'):.3f} "
      f"des_frac={rd_mme_gan.get('desorbed_frac_mean'):.3f}")

# Live AlGaN MME: Al incorporates 1:1 with active N (negligible Al desorption)
# while excess Ga desorbs.  Test synchronous (open_al_s=None) and asynchronous
# (open_al_s=6.0 s while Ga opens for 10.0 s) shutter recipes.
r_des_726 = va.arrhenius_rate(726.0)
ratio_app_al_sync = (1.50 + 0.20) / (0.50 + r_des_726)
tm_als, ym_als, _ = mme_trace(
    t_open=10.0, ratio=ratio_app_al_sync,
    t_closed=(ratio_app_al_sync - 1.0) * 10.0 + 5.0,
    n_cycles=4, noise=0.006, seed=23)
rd_al_sync = va.ga_desorption_pulses(
    tm_als, ym_als, flux_ga_mls=1.50, flux_al_mls=0.20,
    flux_n_mls=0.50, open_s=10.0, open_al_s=None)
x_al_want_sync = 0.20 / (0.50 * ratio_app_al_sync)
check("Live AlGaN MME (sync Al=Ga shutter) recovers 726.0 C and x_Al",
      bool(rd_al_sync) and rd_al_sync['n'] == 4
      and abs(rd_al_sync['headline_temp_C'] - 726.0) < 0.8
      and abs(rd_al_sync['x_al_mean'] - x_al_want_sync) < 0.008,
      f"T={rd_al_sync.get('headline_temp_C', float('nan')):.2f} C "
      f"x_Al={rd_al_sync.get('x_al_mean', float('nan')):.4f} vs {x_al_want_sync:.4f}")

m_iii_async = 1.50 * 10.0 + 0.20 * 6.0
t_grow_async = m_iii_async / (0.50 + r_des_726)
ratio_app_al_async = t_grow_async / 10.0
tm_ala, ym_ala, _ = mme_trace(
    t_open=10.0, ratio=ratio_app_al_async,
    t_closed=(ratio_app_al_async - 1.0) * 10.0 + 5.0,
    n_cycles=4, noise=0.006, seed=29)
rd_al_async = va.ga_desorption_pulses(
    tm_ala, ym_ala, flux_ga_mls=1.50, flux_al_mls=0.20,
    flux_n_mls=0.50, open_s=10.0, open_al_s=6.0)
x_al_want_async = (0.20 * 6.0) / (0.50 * t_grow_async)
check("Live AlGaN MME (async Al=6 s, Ga=10 s) recovers 726.0 C, III/N & x_Al",
      bool(rd_al_async) and rd_al_async['n'] == 4
      and abs(rd_al_async['headline_temp_C'] - 726.0) < 0.8
      and close(rd_al_async['iiiv_true_mean'], m_iii_async / (0.50 * 10.0), 1e-4)
      and abs(rd_al_async['x_al_mean'] - x_al_want_async) < 0.008,
      f"T={rd_al_async.get('headline_temp_C', float('nan')):.2f} C "
      f"III/N={rd_al_async.get('iiiv_true_mean', float('nan')):.3f} "
      f"x_Al={rd_al_async.get('x_al_mean', float('nan')):.4f}")

# Stepped-t_open live MME cycles cancel a slow +6.0 s bilayer clearing offset.
td_mst, yd_mst, _ = ga_desorb_trace(
    temps_C=[722.0, 722.0, 722.0], t_opens=[10.0, 20.0, 30.0],
    flux_ga_mls=1.70, flux_n_mls=0.45, tau_bl_s=9.0, tau_extra_s=6.0,
    biosc=True, noise=0.008, seed=31)
rd_mst = va.ga_desorption_pulses(
    td_mst, yd_mst, flux_ga_mls=1.70, flux_n_mls=0.45, open_s="10, 20, 30")
check("Stepped-t_open live MME slope_fit cancels +6 s tail (722.0 C within 0.8 C)",
      bool(rd_mst) and rd_mst['headline_method'] == 'slope_fit'
      and abs(rd_mst['headline_temp_C'] - 722.0) < 0.8,
      f"method={rd_mst.get('headline_method')} "
      f"T={rd_mst.get('headline_temp_C', float('nan')):.2f} C")

# Desorption-corrected mme_cycles: ratio_true = (1 + Phi_des / Phi_N) * ratio.
tm_c, ym_c, _ = mme_trace(t_open=10.0, ratio=1.6, t_closed=11.0,
                          n_cycles=5, noise=0.006, seed=37)
rc_corr = va.mme_cycles(tm_c, ym_c, open_s=10.0, flux_n_mls=0.50,
                        flux_des_mls=0.25, flux_al_mls=0.15, open_al_s=8.0)
check("mme_cycles applies Ga desorption factor (1 + Phi_des/Phi_N) and x_Al",
      bool(rc_corr) and rc_corr['n'] == 5
      and close(rc_corr['ratio_true_mean'], 1.50 * rc_corr['ratio_mean'], 1e-6)
      and close(rc_corr['desorbed_frac'], 0.25 / 0.75, 1e-6)
      and close(rc_corr['x_al_mean'],
                (0.15 * 8.0) / (0.50 * 10.0 * rc_corr['ratio_mean']), 2e-3),
      f"ratio={rc_corr.get('ratio_mean'):.4f} "
      f"true={rc_corr.get('ratio_true_mean'):.4f} "
      f"x_Al={rc_corr.get('x_al_mean'):.4f}")

# Low-temperature MME where gross consumption <= Phi_N yields n=0 / NaN.
rd_lowt = va.ga_desorption_pulses(
    tm_c, ym_c, flux_ga_mls=0.70, flux_n_mls=0.50, open_s=10.0)
check("Low-T MME with no net III desorption reports unresolved, not a bogus T_sub",
      bool(rd_lowt) and rd_lowt['n'] == 0
      and not np.isfinite(rd_lowt['headline_temp_C'])
      and 'no net group-III desorption' in rd_lowt['pulses'][0]['note'],
      str(rd_lowt.get('pulses', [{}])[0].get('note')))

# 8. Binary Al desorption ("Al polishing" on AlN/sapphire, Phi_Ga=0, Phi_Al>0)
#    and high-temperature AlN MME (Cho/Lee/Page Cornell AlN(0001) preset).
pal = va.III_DESORB_PRESET_MAP['aln_droplet']
check("Cho/Cornell AlN(0001) preset gives 2.83 nm/min at 1095 C",
      close(va.arrhenius_rate(1095.0, ea_eV=pal['ea_eV'], tref_C=pal['tref_C'],
                              rref_mls=pal['rref_mls']) * va.ALN_ML_A * 6.0,
            2.83, 1e-4))
td_alp, yd_alp, _ = ga_desorb_trace(
    temps_C=[1108.0, 1108.0, 1108.0], t_opens=[10.0, 18.0, 26.0],
    flux_ga_mls=0.45, tau_bl_s=8.0, tau_extra_s=5.0, biosc=False, noise=0.008,
    seed=41, ea_eV=pal['ea_eV'], tref_C=pal['tref_C'], rref_mls=pal['rref_mls'])
rd_alp = va.iii_desorption_pulses(
    td_alp, yd_alp, flux_ga_mls=0.0, flux_al_mls=0.45,
    open_s="10, 18, 26", ea_eV=pal['ea_eV'], tref_C=pal['tref_C'],
    rref_mls=pal['rref_mls'])
check("Vacuum Al polishing pulses (Phi_Ga=0, Phi_Al>0, stepped III open) recover 1108 C",
      bool(rd_alp) and rd_alp['species'] == 'Al'
      and rd_alp['headline_method'] == 'slope_fit'
      and abs(rd_alp['headline_temp_C'] - 1108.0) < 1.0,
      f"species={rd_alp.get('species')} method={rd_alp.get('headline_method')} "
      f"T={rd_alp.get('headline_temp_C', float('nan')):.2f} C")

r_al_1110 = va.arrhenius_rate(1110.0, ea_eV=pal['ea_eV'],
                              tref_C=pal['tref_C'], rref_mls=pal['rref_mls'])
ratio_app_aln = 0.85 / (0.45 + r_al_1110)
tm_aln, ym_aln, _ = mme_trace(
    t_open=10.0, ratio=ratio_app_aln,
    t_closed=(ratio_app_aln - 1.0) * 10.0 + 5.0,
    n_cycles=4, noise=0.006, seed=43)
rd_aln = va.iii_desorption_pulses(
    tm_aln, ym_aln, flux_ga_mls=0.0, flux_al_mls=0.85, flux_n_mls=0.45,
    open_s=10.0, ea_eV=pal['ea_eV'], tref_C=pal['tref_C'],
    rref_mls=pal['rref_mls'])
check("High-T binary AlN MME recovers 1110 C, Al/N = 1.889, and omits ternary x_Al",
      bool(rd_aln) and rd_aln['n'] == 4 and rd_aln['species'] == 'Al'
      and abs(rd_aln['headline_temp_C'] - 1110.0) < 1.0
      and close(rd_aln['iiiv_true_mean'], 0.85 / 0.45, 1e-4)
      and not np.isfinite(rd_aln['x_al_mean']),
      f"T={rd_aln.get('headline_temp_C', float('nan')):.2f} C "
      f"Al/N={rd_aln.get('iiiv_true_mean', float('nan')):.3f} "
      f"x_Al={rd_aln.get('x_al_mean')}")

# ---------------------------------------------------------------------------


def test_all_checks():
    """pytest entry point: the checks above ran at import time."""
    assert not _fails, f"{len(_fails)} FAILED: " + ", ".join(_fails)


if __name__ == "__main__":
    print()
    if _fails:
        print(f"{len(_fails)} FAILED: " + ", ".join(_fails))
        sys.exit(1)
    print("all checks passed")
