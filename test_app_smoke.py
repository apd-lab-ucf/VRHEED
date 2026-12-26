"""End-to-end smoke test for the VRHEED GUI in file-analysis mode.

Run with ``QT_QPA_PLATFORM=offscreen python test_app_smoke.py`` -- no camera
needed.  It writes a synthetic RHEED video whose spot oscillates at exactly
0.30 Hz, replays it through the real app at 10x, and checks that every frame
became one sample, that the FFT recovers the rate, and that CSV export,
session files, seeking and persistent settings all behave.  Settings and the
log are redirected to a temp dir so the operator's real configuration is
never touched.

Exit status is non-zero on any failure, so it can gate a build.
"""

import os
import re
import sys
import csv
from collections import deque
import json
import time
import tempfile
import threading

# Headless Qt and sandboxed settings/log MUST be set before main is imported.
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
_TMP = tempfile.mkdtemp(prefix="vrheed_smoke_")
os.environ['VRHEED_SETTINGS_FILE'] = os.path.join(_TMP, "settings.ini")
os.environ['VRHEED_LOG_FILE'] = os.path.join(_TMP, "vrheed.log")

try:
    import numpy as np
    import cv2
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import QEventLoop
except ImportError as e:
    print(f"SKIP  {e.name or e} not available")
    sys.exit(0)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_fails = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        _fails.append(name)


# --- synthetic RHEED video --------------------------------------------------

FPS, DUR, F0 = 30.0, 40.0, 0.30
W, H = 640, 480
N_FRAMES = int(FPS * DUR)


def make_video(path):
    """Gaussian spot, intensity oscillating at F0 with a slow decay plus noise.

    MJPG in an .avi is the codec OpenCV can both write and read back with a
    reliable frame count on every platform; mp4v often lies about the count.
    """
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:H, 0:W]
    spot = np.exp(-(((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (2 * 18.0 ** 2)))
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), FPS, (W, H))
    if not wr.isOpened():
        return False
    for k in range(N_FRAMES):
        t = k / FPS
        amp = 150.0 * (0.6 + 0.4 * np.sin(2 * np.pi * F0 * t)) * np.exp(-t / 90.0)
        img = 20.0 + amp * spot + rng.normal(0, 3.0, (H, W))
        img = np.clip(img, 0, 255).astype(np.uint8)
        wr.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    wr.release()
    return True


def pump(app, seconds):
    """Run the Qt event loop for ``seconds`` of wall-clock time."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents(QEventLoop.AllEvents, 20)
        time.sleep(0.001)


def pump_until(app, cond, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents(QEventLoop.AllEvents, 20)
        if cond():
            return True
        time.sleep(0.001)
    return cond()


# ---------------------------------------------------------------------------

video_path = os.path.join(_TMP, "osc.avi")
check("synthetic video written", make_video(video_path))
cap = cv2.VideoCapture(video_path)
n_read = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
check("cv2 reads back the frame count", n_read == N_FRAMES, f"got {n_read}")

app = QApplication.instance() or QApplication([sys.argv[0]])
import main  # noqa: E402  (after the environment is prepared)
import vrheed_analysis as va  # noqa: E402

main._setup_logging()
main._install_excepthook()

win = main.VRHEED_App()
win.resize(1400, 900)
win.show()
pump(app, 0.2)
check("opens in file-analysis mode without PySpin",
      win.source_mode == 'camera' and win.cam is None)
# A version, not a particular one: the CSV and session writers stamp it, so
# what matters is that it is there and looks like a release number.
check("version string present",
      bool(re.fullmatch(r"\d+\.\d+\.\d+", main.__version__)), main.__version__)

# --- replay every frame at 10x ----------------------------------------------

win._open_video(video_path)
check("video opened", win.video_cap is not None and win.source_mode == 'file')
check("history length uses the file fps",
      win._history_maxlen() == int(win.hist_spin.value() * 60 * FPS),
      f"got {win._history_maxlen()}")
roi_idx = win._add_roi([0.40, 0.35, 0.60, 0.65])          # around the spot
win.speed_spin.setValue(10.0)
check("play timer uses the fixed tick",
      win.play_timer.interval() == main.PLAY_TICK_MS)

t0 = time.monotonic()
finished = pump_until(app, lambda: not win.play_timer.isActive(), timeout=180)
pump(app, 0.3)                       # let the UI loop drain the tail
elapsed = time.monotonic() - t0
check("playback reached the end of the video", finished, f"{elapsed:.1f} s")

hist = np.array(win.histories[roi_idx], dtype=float)
tim = np.array(win.times[roi_idx], dtype=float)
check("one sample per video frame (no aliasing at 10x)",
      hist.size == N_FRAMES, f"{hist.size} samples for {N_FRAMES} frames")
check("timestamps strictly increasing",
      tim.size > 1 and np.all(np.diff(tim) > 0))
check("timestamps follow the file frame rate",
      tim.size > 1 and abs(np.median(np.diff(tim)) - 1 / FPS) < 1e-6)
check("replay at 10x was actually faster than real time",
      elapsed < DUR, f"{elapsed:.1f} s for a {DUR:.0f} s video")

win._update_plots(force=True)
cached = win._fft_cache.get(roi_idx)
rate = cached[0] if cached else float('nan')
check("FFT growth rate within 3% of 0.30 Hz",
      np.isfinite(rate) and abs(rate - F0) <= 0.03 * F0, f"got {rate:.4f} Hz")
rate_direct, _, _ = va.compute_growth_rate(hist, times=tim, fmin=0.05, fmax=2.0)
check("cached rate matches a direct compute",
      abs(rate - rate_direct) < 1e-9, f"{rate:.5f} vs {rate_direct:.5f}")
check("metric panel shows the rate",
      win.metric_labels['freq'].text() not in ("---", ""),
      win.metric_labels['freq'].text())
# Switching the active ROI must also bypass the peak-count / damped-sine
# throttle, not just the FFT cache, or those two lines lag by 0.5 s.
win._last_stat_time = time.monotonic()
win._sync_metric_combo()
check("selecting an ROI forces the peak-count and fit lines to refresh",
      win._last_stat_time == 0.0 and win._fft_dirty)

# --- CSV export ---------------------------------------------------------------

csv_path = os.path.join(_TMP, "trace.csv")
win._save_csv(csv_path)
rows = []
with open(csv_path, newline='') as f:
    for r in csv.reader(l for l in f if not l.startswith('#')):
        rows.append(r)
check("CSV has header + one row per sample",
      len(rows) == hist.size + 1, f"{len(rows) - 1} data rows")
check("CSV header names the ROI",
      rows and rows[0][:3] == ["Frame", "Time_s", f"ROI_{roi_idx}"])
with open(csv_path) as f:
    head = f.read(4000)
check("CSV metadata carries version and log path",
      f"VRHEED version: {main.__version__}" in head and "Log file:" in head)

# --- seek backwards truncates ----------------------------------------------

seek_to = 600
win._seek_video(seek_to)
pump(app, 0.3)
hist2 = np.array(win.histories[roi_idx], dtype=float)
tim2 = np.array(win.times[roi_idx], dtype=float)
# Playback is stopped (end of video) but not paused, so the frame AT the seek
# position is shown and recorded once: 600 earlier samples + that one.
check("seek backwards truncates the history",
      hist2.size in (seek_to, seek_to + 1), f"{hist2.size} samples left")
check("no sample later than the seek position",
      tim2.size and tim2.max() <= seek_to / FPS + 1e-6, f"max t {tim2.max():.3f}")
check("timestamps still strictly increasing after seek",
      np.all(np.diff(tim2) > 0))
check("frame at the seek position was displayed",
      win.last_raw_frame is not None and win.frame_queue.empty())
check("position readout follows the seek",
      win._video_index in (seek_to, seek_to + 1), str(win._video_index))

# --- session JSON round trip -------------------------------------------------

win.roi_boxes[roi_idx]['metric'] = 'max'
win.sim_a.setValue(4.123)
win._set_sim_origin(0.42, 0.81)
box_before = list(win.roi_boxes[roi_idx]['box'])
sess = os.path.join(_TMP, "rois.json")
win._save_session(sess)
with open(sess) as f:
    payload = json.load(f)
check("session file is version 3", payload.get('version') == 3)
check("session stores the Simulate tab",
      abs(payload['sim']['a'] - 4.123) < 1e-9 and
      payload['sim']['origin'] == [0.42, 0.81])

win.sim_a.setValue(3.0)
win._set_sim_origin(0.5, 0.5)
win._load_session(sess)
check("session round-trips the ROI box and metric",
      len(win.roi_boxes) == 1 and
      np.allclose(win.roi_boxes[0]['box'], box_before) and
      win.roi_boxes[0]['metric'] == 'max')
check("session round-trips the Simulate tab",
      abs(win.sim_a.value() - 4.123) < 1e-9 and
      np.allclose(win._sim_origin, (0.42, 0.81)))

# v1 (bare lists) and v2 (no sim block) files must still load.
for ver, rois in ((1, [[0.1, 0.1, 0.3, 0.3]]),
                  (2, [{'box': [0.1, 0.1, 0.3, 0.3], 'metric': 'fwhm'}])):
    p = os.path.join(_TMP, f"v{ver}.json")
    with open(p, 'w') as f:
        json.dump({'version': ver, 'rois': rois}, f)
    win._load_session(p)
    check(f"loads a v{ver} session", len(win.roi_boxes) == 1)

# --- MME shutter-cycle analysis ---------------------------------------------

def mme_history(fs=30.0, t_open=10.0, ratio=1.8, t_closed=10.0, n=5):
    """Square-ish MME transient: plateau, open (decay), recovery, plateau."""
    t_cons = (ratio - 1.0) * t_open
    t = np.arange(0.0, 3.0 + n * (t_open + t_closed) + 2.0, 1.0 / fs)
    y = np.full_like(t, 100.0)
    for k in range(n):
        a = 3.0 + k * (t_open + t_closed)
        f, g = a + t_open, a + t_open + t_cons
        m = (t >= a) & (t < f)
        y[m] = 40.0 + 60.0 * np.exp(-(t[m] - a) / 1.0)
        y_f = 40.0 + 60.0 * np.exp(-t_open)
        m = (t >= f) & (t < g)
        y[m] = y_f + (100.0 - y_f) * (t[m] - f) / t_cons
    return t, y + np.random.default_rng(2).normal(0, 0.5, t.size)


win._clear_rois()
mi = win._add_roi([0.40, 0.35, 0.60, 0.65], metric='mean')
mt, my = mme_history()
win.histories[mi].extend(my.tolist())
win.times[mi].extend(mt.tolist())
win.region.setRegion([0.0, float(mt[-1])])
win.time_mme_cb.setChecked(True)
pump_until(app, lambda: "III/V =" in win.mme_label.text(), timeout=5)
res = win._mme_result
check("MME label reports III/V", "III/V =" in win.mme_label.text(),
      win.mme_label.text())
check("MME ratio from the GUI is 1.8 within 2%",
      res and abs(res['ratio_mean'] - 1.8) < 0.036 and res['n'] >= 4,
      f"n={res.get('n')} ratio={res.get('ratio_mean')}")
win._update_plots(force=True)
check("MME markers drawn on the time plot", len(win._mme_items) > 0,
      f"{len(win._mme_items)} items")

check("III/V headline sits with the growth rates",
      win.mme_ratio_value.isVisible()
      and win.mme_ratio_value.text().startswith(f"{res['ratio_mean']:.3f}")
      and win.mme_cycles_value.text().startswith(str(res['n'])),
      f"{win.mme_ratio_value.text()} / {win.mme_cycles_value.text()}")
ratio_txt = [it.toPlainText() for p, it in win._mme_items
             if p is win.plot_time and isinstance(it, main.pg.TextItem)
             and it.toPlainText().startswith("III/V")]
want = [f"III/V\n{c['ratio']:.2f}" for c in res['cycles']
        if main.np.isfinite(c['ratio'])]
check("each cycle's III/V is written on the time plot",
      len(ratio_txt) == len(res['cycles'])
      and all(any(t.startswith(w) for t in ratio_txt) for w in want),
      f"{ratio_txt[:3]}")

mme_csv = os.path.join(_TMP, "mme.csv")
win._export_mme(mme_csv)
with open(mme_csv) as f:
    lines = f.read().splitlines()
mrows = list(csv.reader(l for l in lines if not l.startswith('#')))
check("MME export has a header and one row per cycle",
      mrows and mrows[0][:2] == ['cycle', 'A'] and len(mrows) - 1 == len(res['cycles']),
      f"{len(mrows) - 1} rows")
check("MME export records how A was found",
      any(l.startswith("# A: detected") for l in lines))

win.mme_open_spin.setValue(10.0)
pump_until(app, lambda: win._mme_result.get('method') == 'recipe', timeout=3)
check("changing the recipe open time recomputes while paused",
      win._mme_result.get('method') == 'recipe'
      and abs(win._mme_result['ratio_mean'] - 1.8) < 0.036,
      str(win._mme_result.get('ratio_mean')))
win.mme_open_spin.setValue(0.0)

win.time_deriv_cb.setChecked(True)
xd, yd = win.deriv_curves[mi].getData()
check("dI/dt panel shown with a signed derivative",
      win.plot_deriv.isVisible() and yd is not None
      and yd.min() < -10 and yd.max() > 1, f"{yd.min():.1f}..{yd.max():.1f}")
xv, yv = win.time_curves[mi].getData()
check("time plot still shows the values, not the derivative",
      yv is not None and yv.min() > 30, f"min {yv.min():.1f}")
check("dI/dt panel shares the time axis",
      win.plot_deriv.getViewBox().linkedView(0) is win.plot_time.getViewBox())
check("MME markers on the dI/dt panel too",
      any(p is win.plot_deriv for p, _ in win._mme_items))
check("dI/dt panel label says derivative",
      "d/dt" in win.plot_deriv.getAxis('left').labelText)
win.time_deriv_cb.setChecked(False)
check("hiding dI/dt removes its curves and markers",
      not win.plot_deriv.isVisible() and not win.deriv_curves
      and not any(p is win.plot_deriv for p, _ in win._mme_items))

# The FFT pane can be hidden; the rest of the dashboard keeps working.
win.show_fft_cb.setChecked(False)
win._update_plots(force=True)
check("unticking FFT hides the FFT pane, time plot stays",
      win.fft_pane.isHidden() and not win.plot_time.isHidden()
      and win.time_curves and win._mme_result)
win.show_fft_cb.setChecked(True)
check("ticking FFT shows it again", not win.fft_pane.isHidden())

# Once the history deque is full its length stops changing; new samples
# must still trigger a recompute.
key_before = win._mme_key
win.times[mi] = deque(list(win.times[mi])[1:] + [float(mt[-1]) + 1 / 30.0],
                      maxlen=len(win.times[mi]))
win.histories[mi] = deque(list(win.histories[mi])[1:] + [100.0],
                          maxlen=len(win.histories[mi]))
win._mme_last_time = 0.0
win._update_plots(force=True)
check("MME recomputes on new samples even when the count is unchanged",
      win._mme_key != key_before)
win.time_logy_cb.setChecked(True)
check("Log Y re-places the MME labels at once",
      all(not isinstance(it, main.pg.TextItem) or it.pos().y() < 3
          for _p, it in win._mme_items))
win.time_logy_cb.setChecked(False)

win.region.setRegion([5.0, 9.0])                 # inside one open phase
pump(app, 0.6)
check("a selection with no whole cycle says so",
      "no complete cycle" in win.mme_label.text()
      or "select at least" in win.mme_label.text(), win.mme_label.text())
check("and draws no markers", len(win._mme_items) == 0)

win.region.setRegion([0.0, float(mt[-1])])
pump(app, 0.6)
win._delete_roi(mi)
check("deleting the ROI removes the MME markers", len(win._mme_items) == 0)
win.time_mme_cb.setChecked(False)
check("MME label hidden when off", not win.mme_label.isVisible())
check("III/V headline hidden when off", not win.mme_ratio_value.isVisible())

# --- Ga desorption & substrate-temperature thermometry ----------------------

def desorb_history(temps_C=(724.0, 724.0, 724.0), t_opens=15.0,
                   flux_ga=1.05, fs=30.0, extra_bl=0.0,
                   flux_n=0.0, flux_al=0.0):
    """Synthetic Ga desorption trace with droplet shelf and bioscillation."""
    opens = ([float(t_opens)] * len(temps_C)
             if isinstance(t_opens, (int, float)) else [float(x) for x in t_opens])
    events, cur = [], 3.0
    for tc, top in zip(temps_C, opens):
        r_des = va.arrhenius_rate(tc)
        t_des = ((flux_ga + flux_al) / (flux_n + r_des) - 1.0) * top + extra_bl
        tbl = min(5.0, 0.8 * t_des)
        events.append((cur, cur + top, cur + top + (t_des - tbl), cur + top + t_des))
        cur += top + t_des + 5.0
    t = np.arange(0.0, cur + 2.0, 1.0 / fs)
    y = np.full_like(t, 100.0)
    for a, f, d_pt, g in events:
        t1 = 1.5
        m1 = (t >= a) & (t < a + t1)
        y[m1] = 100.0 - 75.0 * (t[m1] - a) / t1
        m23 = (t >= a + t1) & (t < d_pt)
        y[m23] = 25.0
        m4 = (t >= d_pt) & (t < g)
        v = (t[m4] - d_pt) / max(g - d_pt, 1e-6)
        y[m4] = np.where(
            v < 0.30, 25.0 + 35.0 * (v / 0.30),
            np.where(v < 0.50, 60.0 - 22.0 * ((v - 0.30) / 0.20),
                     38.0 + 62.0 * ((v - 0.50) / 0.50)))
    return t, y + np.random.default_rng(4).normal(0, 0.6, t.size)


win._clear_rois()
di = win._add_roi([0.40, 0.35, 0.60, 0.65], metric='mean')
dt, dy = desorb_history()
win.histories[di].extend(dy.tolist())
win.times[di].extend(dt.tolist())
win.region.setRegion([0.0, float(dt[-1])])

win.desorb_flux_spin.setValue(1.05)
win.desorb_unit_combo.setCurrentIndex(0)         # ML/s
win.desorb_open_edit.setText("15")
win.time_mme_cb.setChecked(True)
win.time_desorb_cb.setChecked(True)
check("checking Ga desorb unchecks MME overlay so labels do not collide",
      not win.time_mme_cb.isChecked() and win.time_desorb_cb.isChecked())

pump_until(app, lambda: "T_sub =" in win.desorb_label.text(), timeout=5)
dres = win._desorb_result
check("Ga desorb label reports T_sub", "T_sub =" in win.desorb_label.text(),
      win.desorb_label.text())
check("Ga desorb GUI recovers 724.0 C within 0.8 C",
      bool(dres) and dres['n'] == 3
      and abs(dres['headline_temp_C'] - 724.0) < 0.8,
      f"n={dres.get('n')} T={dres.get('headline_temp_C')}")
check("T_sub headline sits in Growth Metrics",
      win.desorb_temp_value.isVisible()
      and win.desorb_temp_value.text().startswith(f"{dres['headline_temp_C']:.1f}")
      and "ML/s" in win.desorb_rate_value.text(),
      f"{win.desorb_temp_value.text()} / {win.desorb_rate_value.text()}")

win._update_plots(force=True)
check("Ga desorb markers drawn on the time plot (incl. D for droplets)",
      len(win._desorb_items) > 0
      and any(isinstance(it, main.pg.TextItem) and it.toPlainText() == 'D'
              for p, it in win._desorb_items if p is win.plot_time),
      f"{len(win._desorb_items)} items")
temp_labels = [it.toPlainText() for p, it in win._desorb_items
               if p is win.plot_time and isinstance(it, main.pg.TextItem)
               and "°C" in it.toPlainText()]
check("each pulse's T_sub (°C) is written on the time plot",
      len(temp_labels) == 3, str(temp_labels))

# Unit switch ML/s -> nm/min gives identical temperature.
win.ml_spin.setValue(2.593)
win.desorb_unit_combo.setCurrentIndex(1)         # nm/min
win.desorb_flux_spin.setValue(1.05 * 2.593 * 6.0)
win._refresh_desorb(force=True)
check("nm/min Ga flux unit gives identical T_sub",
      abs(win._desorb_result['headline_temp_C'] - dres['headline_temp_C']) < 0.05,
      f"{win._desorb_result['headline_temp_C']:.3f} vs {dres['headline_temp_C']:.3f}")
win.desorb_unit_combo.setCurrentIndex(0)
win.desorb_flux_spin.setValue(1.05)

# dI/dt and Log Y compatibility.
win.time_deriv_cb.setChecked(True)
check("Ga desorb markers drawn on dI/dt panel too",
      any(p is win.plot_deriv for p, _ in win._desorb_items))
win.time_logy_cb.setChecked(True)
check("Log Y re-places Ga desorb labels at once",
      all(not isinstance(it, main.pg.TextItem) or it.pos().y() < 3
          for p, it in win._desorb_items if p is win.plot_time))
win.time_logy_cb.setChecked(False)
win.time_deriv_cb.setChecked(False)

# CSV export for Ga desorption.
des_csv = os.path.join(_TMP, "ga_desorb.csv")
win._export_desorb(des_csv)
with open(des_csv) as f:
    dlines = f.read().splitlines()
drows = list(csv.reader(l for l in dlines if not l.startswith('#')))
check("Ga desorb export has header + one row per pulse",
      drows and drows[0][:3] == ['pulse', 'regime', 'A']
      and len(drows) - 1 == len(dres['pulses']),
      f"{len(drows) - 1} rows")
check("Ga desorb export records Arrhenius calibration",
      any(l.startswith("# arrhenius_E_a_eV: 2.832") for l in dlines))

# Stepped t_open sequence in GUI ("10, 20, 30").
dt_s, dy_s = desorb_history(temps_C=(719.0, 719.0, 719.0),
                            t_opens=(10.0, 20.0, 30.0), flux_ga=1.00,
                            extra_bl=6.0)
win.histories[di].clear(); win.times[di].clear()
win.histories[di].extend(dy_s.tolist())
win.times[di].extend(dt_s.tolist())
win.region.setRegion([0.0, float(dt_s[-1])])
win.desorb_flux_spin.setValue(1.00)
win.desorb_open_edit.setText("10, 20, 30")
win._refresh_desorb(force=True)
check("GUI stepped Open (s) triggers slope fit and cancels +6 s bilayer offset",
      win._desorb_result.get('headline_method') == 'slope_fit'
      and abs(win._desorb_result['headline_temp_C'] - 719.0) < 0.8
      and "slope dt_des/dt_open" in win.desorb_label.text(),
      win.desorb_label.text())

# Preset switching & auto-switch to Custom when editing Arrhenius spinboxes.
win.desorb_preset_combo.setCurrentIndex(
    win.desorb_preset_combo.findData('brown_bilayer'))
check("selecting brown_bilayer preset updates E_a and switches protocol to bilayer",
      close_ea := abs(win.desorb_ea_spin.value() - 2.430) < 1e-6
      and win.desorb_mode_combo.currentData() == 'bilayer'
      and not win.desorb_flux_spin.isEnabled())
win.desorb_tref_spin.setValue(715.5)
check("editing T_ref automatically switches preset to Custom",
      win.desorb_preset_combo.currentData() == 'custom')

# Session JSON round-trip preserves version 3 and desorb block.
des_sess = os.path.join(_TMP, "desorb_sess.json")
win._save_session(des_sess)
with open(des_sess) as f:
    dpay = json.load(f)
check("session with desorb settings stays version 3",
      dpay.get('version') == 3 and dpay['desorb']['tref_C'] == 715.5)
win.desorb_tref_spin.setValue(700.0)
win.desorb_open_edit.setText("")
win._load_session(des_sess)
check("session round-trips Desorb tab settings",
      abs(win.desorb_tref_spin.value() - 715.5) < 1e-6
      and win.desorb_open_edit.text() == "10, 20, 30"
      and win.desorb_preset_combo.currentData() == 'custom')

# Two-way recipe shutter-open sync & coupled AlGaN MME <-> Ga desorb handoff.
win.desorb_preset_combo.setCurrentIndex(
    win.desorb_preset_combo.findData('heying_droplet'))
win.mme_open_spin.setValue(12.5)
check("MME Shutter open (s) syncs to Desorb Ga open (s)",
      win.desorb_open_edit.text() == "12.5", win.desorb_open_edit.text())
win.desorb_open_edit.setText("8.0")
check("Desorb single Ga open (s) syncs back to MME Shutter open (s)",
      abs(win.mme_open_spin.value() - 8.0) < 1e-6,
      f"got {win.mme_open_spin.value()}")
win.desorb_open_edit.setText("10, 20, 30")
check("stepped Ga open list leaves MME single Shutter open untouched",
      abs(win.mme_open_spin.value() - 8.0) < 1e-6,
      f"got {win.mme_open_spin.value()}")

r_al_725 = (1.50 + 0.20) / (0.50 + va.arrhenius_rate(725.0))
dt_al, dy_al = mme_history(
    t_open=10.0, ratio=r_al_725,
    t_closed=(r_al_725 - 1.0) * 10.0 + 5.0, n=4)
win.histories[di].clear(); win.times[di].clear()
win.histories[di].extend(dy_al.tolist())
win.times[di].extend(dt_al.tolist())
win.region.setRegion([0.0, float(dt_al[-1])])
win.desorb_flux_spin.setValue(1.50)
win.desorb_flux_n_spin.setValue(0.50)
win.desorb_flux_al_spin.setValue(0.20)
win.desorb_open_al_spin.setValue(0.0)   # "= Ga" synchronous shutter
win.desorb_open_edit.setText("10")
win._refresh_desorb(force=True)
check("GUI AlGaN MME desorb mode recovers 725.0 C, III/N = 3.40, and x_Al",
      win.desorb_label.text().startswith("AlGaN MME desorb:")
      and abs(win._desorb_result.get('headline_temp_C', float('nan')) - 725.0) < 0.8
      and "III/N 3.40" in win.desorb_label.text()
      and "x_Al =" in win.desorb_label.text(),
      win.desorb_label.text())

win._copy_desorb_temp_to_mme()
check("→MME button copies measured T_sub into MME T spinbox",
      abs(win.mme_tsub_spin.value()
          - round(win._desorb_result['headline_temp_C'], 1)) < 1e-6,
      f"got {win.mme_tsub_spin.value()}")

win.time_mme_cb.setChecked(True)
win._refresh_mme(force=True)
check("MME points displays desorption-corrected supplied III/V and x_Al",
      not win.time_desorb_cb.isChecked()
      and "III/V (supplied) =" in win.mme_label.text()
      and "Ga desorbed @" in win.mme_label.text()
      and "x_Al =" in win.mme_label.text()
      and abs(win._mme_result.get('ratio_true_mean', float('nan')) - 3.40) < 0.08,
      win.mme_label.text())

mme_corr_csv = os.path.join(_TMP, "mme_desorb_corr.csv")
win._export_mme(mme_corr_csv)
with open(mme_corr_csv) as f:
    mc_lines = f.read().splitlines()
mc_rows = list(csv.reader(l for l in mc_lines if not l.startswith('#')))
check("MME export records Ga desorption correction header and ratio_true/x_al columns",
      any(l.startswith("# mme_Phi_des_ML_per_s:") for l in mc_lines)
      and 'ratio_true' in mc_rows[0] and 'x_al' in mc_rows[0]
      and mc_rows[1][mc_rows[0].index('ratio_true')] != '')

win.time_mme_cb.setChecked(False)
win.time_desorb_cb.setChecked(True)
check("desorb overlay checkbox is labelled III desorb",
      win.time_desorb_cb.text() == "III desorb", win.time_desorb_cb.text())

# Binary Al desorption ("Al polishing", Phi_Ga=0, Phi_Al>0) & >1100 C handoff.
pal_ui = va.III_DESORB_PRESET_MAP['aln_droplet']
win.desorb_preset_combo.setCurrentIndex(
    win.desorb_preset_combo.findData('aln_droplet'))
r_al_1105 = va.arrhenius_rate(1105.0, ea_eV=pal_ui['ea_eV'],
                              tref_C=pal_ui['tref_C'], rref_mls=pal_ui['rref_mls'])
dt_alp_ui, dy_alp_ui = mme_history(
    t_open=10.0, ratio=0.55 / r_al_1105,
    t_closed=(0.55 / r_al_1105 - 1.0) * 10.0 + 5.0, n=3)
win.histories[di].clear(); win.times[di].clear()
win.histories[di].extend(dy_alp_ui.tolist())
win.times[di].extend(dt_alp_ui.tolist())
win.region.setRegion([0.0, float(dt_alp_ui[-1])])
win.desorb_flux_spin.setValue(0.0)
win.desorb_flux_n_spin.setValue(0.0)
win.desorb_flux_al_spin.setValue(0.55)
win.desorb_open_edit.setText("10")
win._refresh_desorb(force=True)
win._copy_desorb_temp_to_mme()
check("GUI binary Al desorption (Phi_Ga=0, Phi_Al=0.55) recovers ~1105 C & copies to MME T",
      win.desorb_label.text().startswith("Al desorb:")
      and abs(win._desorb_result.get('headline_temp_C', float('nan')) - 1105.0) < 1.2
      and abs(win.mme_tsub_spin.value() - 1105.0) < 1.2,
      win.desorb_label.text())

win.desorb_preset_combo.setCurrentIndex(
    win.desorb_preset_combo.findData('heying_droplet'))
win.desorb_flux_spin.setValue(0.80)
win.desorb_flux_n_spin.setValue(0.0)
win.desorb_flux_al_spin.setValue(0.0)
win.mme_tsub_spin.setValue(0.0)

win._delete_roi(di)
check("deleting the ROI removes Ga desorb markers", len(win._desorb_items) == 0)
win.time_desorb_cb.setChecked(False)
check("Ga desorb label and headline hidden when off",
      not win.desorb_label.isVisible() and not win.desorb_temp_value.isVisible())

# --- crash-proofing --------------------------------------------------------

win._clear_rois()
win.frame_queue.put(("not a frame", 0.0))
win._ui_loop()                       # must not raise
win.frame_queue.put(("not a frame", 0.0))
win._ui_loop()
check("bad frame does not kill the UI loop", True)
check("bad frame logged once", len(win._logged_errors) == 1,
      f"{len(win._logged_errors)} distinct")
with open(os.environ['VRHEED_LOG_FILE']) as f:
    log_text = f.read()
check("traceback written to the log",
      "frame pipeline" in log_text and "Traceback" in log_text)
check("excepthook installed", sys.excepthook is main._excepthook)
try:
    main._excepthook(RuntimeError, RuntimeError("synthetic"), None)
    check("excepthook does not abort", True)
except BaseException as e:            # pragma: no cover
    check("excepthook does not abort", False, repr(e))
# The same hook serves threading.excepthook; from a worker thread it must log
# and return without touching any widget.
win.statusBar().showMessage("sentinel", 0)
th = threading.Thread(target=main._excepthook,
                      args=(RuntimeError, RuntimeError("from a worker thread"), None))
th.start(); th.join(5.0)
pump(app, 0.05)
check("excepthook from a worker thread leaves the GUI alone",
      not th.is_alive() and win.statusBar().currentMessage() == "sentinel",
      win.statusBar().currentMessage())
with open(os.environ['VRHEED_LOG_FILE']) as f:
    check("worker-thread exception still reaches the log",
          "from a worker thread" in f.read())

# --- persistent settings -----------------------------------------------------

win.energy_spin.setValue(15.0)
win.cmap_combo.setCurrentIndex(3)
win.close()
pump(app, 0.1)
win2 = main.VRHEED_App()
check("QSettings round-trips a changed energy",
      abs(win2.energy_spin.value() - 15.0) < 1e-9, f"got {win2.energy_spin.value()}")
check("QSettings round-trips the colormap", win2.cmap_combo.currentIndex() == 3)
check("QSettings round-trips the shadow-edge origin",
      np.allclose(win2._sim_origin, (0.42, 0.81)), str(win2._sim_origin))
win2._reset_settings()
check("reset restores the default energy", abs(win2.energy_spin.value() - 20.0) < 1e-9)
check("reset restores the default origin", win2._sim_origin == (0.5, 0.75))
win2.close()
check("settings live in the sandbox, not the user's profile",
      os.path.exists(os.environ['VRHEED_SETTINGS_FILE']))

# ---------------------------------------------------------------------------

print()
if _fails:
    print(f"{len(_fails)} FAILED: " + ", ".join(_fails))
    sys.exit(1)
print(f"all checks passed  ({_TMP})")
