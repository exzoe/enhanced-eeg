import sys
import time
import csv
import math
import threading
import queue
from datetime import datetime
from collections import deque

import numpy as np
from scipy.stats import spearmanr

from pylsl import StreamInlet, resolve_streams

try:
    import winsound
except Exception:
    winsound = None

from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QListWidget, QLabel, QMessageBox,
    QDoubleSpinBox, QSpinBox, QComboBox, QCheckBox,
    QScrollArea, QGroupBox, QFileDialog, QGridLayout
)
from PySide6.QtCore import QTimer, Qt

import pyqtgraph as pg
from pyqtgraph import GraphicsLayoutWidget


CHANNEL_NAMES = [
    "FP1-A1", "FP2-A2",
    "F3-A1",  "F4-A2",
    "C3-A1",  "C4-A2",
    "P3-A1",  "P4-A2",
    "O1-A1",  "O2-A2",
    "F7-A1",  "F8-A2",
    "T3-A1",  "T4-A2",
    "T5-A1",  "T6-A2",
    "ECG"
]
N_CH = len(CHANNEL_NAMES)
GUI_FPS = 25
DISPLAY_SEC = 5
LOG_FLUSH_N = 50
TEST_STREAM_LABEL = "[TEST MODE] Simulated EEG stream"


def ch_color(i):
    return pg.intColor(i, hues=max(N_CH, 1))


class TestInlet:
    """Простейший генератор тестового EEG-потока без реального прибора."""

    def __init__(self, fs=250, n_ch=N_CH):
        self.fs = fs
        self.n_ch = n_ch
        self.phase = np.zeros(n_ch, dtype=np.float64)
        self.freqs = np.array([
            10.0, 11.0, 8.0, 12.0, 9.5, 10.5, 7.5, 13.0,
            6.0, 14.0, 9.0, 11.5, 8.5, 12.5, 7.0, 13.5, 1.2
        ], dtype=np.float64)
        if len(self.freqs) < n_ch:
            extra = np.linspace(5.0, 15.0, n_ch - len(self.freqs))
            self.freqs = np.concatenate([self.freqs, extra])
        self.amps = np.linspace(20.0, 60.0, n_ch)
        self.start_time = time.time()
        self.sample_index = 0

    def pull_chunk(self, timeout=0.02, max_samples=256):
        chunk_len = max(1, min(int(self.fs * timeout), 32))
        times = []
        chunk = []
        for _ in range(chunk_len):
            t = self.sample_index / self.fs
            base = self.amps * np.sin(2 * np.pi * self.freqs[:self.n_ch] * t + self.phase)
            drift = 8.0 * np.sin(2 * np.pi * 0.3 * t)
            noise = np.random.normal(0, 2.5, self.n_ch)
            sample = base + drift + noise
            if self.n_ch >= 2:
                shared = 5.0 * np.sin(2 * np.pi * 10.0 * t)
                sample[0] += shared
                sample[1] += shared
            chunk.append(sample.tolist())
            times.append(self.start_time + t)
            self.sample_index += 1
        time.sleep(timeout)
        return chunk, times


class DataThread(threading.Thread):
    def __init__(self, inlet, fs, log_file, log_writer,
                 disp_lock, disp_buffers, corr_job_q,
                 save_indices=None):
        super().__init__(daemon=True)
        self.inlet = inlet
        self.fs = fs
        self.log_file = log_file
        self.log_writer = log_writer
        self.disp_lock = disp_lock
        self.disp_buffers = disp_buffers
        self.corr_job_q = corr_job_q
        self.save_indices = list(save_indices) if save_indices is not None else list(range(N_CH))

        self.running = True
        self.corr_active = False
        self.window_size = 500
        self.step_size = 50
        self.corr_ring = deque()
        self.samples_step = 0

        self.rgb_active = False
        self.rgb_rings = [deque() for _ in range(6)]
        self.rgb_ch_idx = list(range(6))
        self._flush_cnt = 0

    def run(self):
        while self.running:
            chunk, timestamps = self.inlet.pull_chunk(timeout=0.02, max_samples=256)
            if not chunk:
                continue

            rows = []
            disp_batch = {ch: [] for ch in CHANNEL_NAMES}

            for sample, ts in zip(chunk, timestamps):
                t = ts if ts else time.time()
                row = [f"{t:.6f}"]
                for i in self.save_indices:
                    v = sample[i] if i < len(sample) else 0.0
                    row.append(f"{v:.4f}")
                rows.append(row)

                for i, ch in enumerate(CHANNEL_NAMES):
                    if i < len(sample):
                        disp_batch[ch].append(sample[i])

                if self.corr_active:
                    self.corr_ring.append(sample)
                    self.samples_step += 1
                    if self.samples_step >= self.step_size:
                        self.samples_step = 0
                        if len(self.corr_ring) >= self.window_size:
                            try:
                                self.corr_job_q.put_nowait((list(self.corr_ring), t))
                            except queue.Full:
                                pass

                if self.rgb_active:
                    for k, ci in enumerate(self.rgb_ch_idx):
                        if ci < len(sample):
                            self.rgb_rings[k].append(sample[ci])

            for row in rows:
                self.log_writer.writerow(row)
            self._flush_cnt += len(rows)
            if self._flush_cnt >= LOG_FLUSH_N:
                self.log_file.flush()
                self._flush_cnt = 0

            with self.disp_lock:
                for ch in CHANNEL_NAMES:
                    self.disp_buffers[ch].extend(disp_batch[ch])

    def stop(self):
        self.running = False

    def set_corr(self, active, window_size=500, step_size=50):
        self.window_size = window_size
        self.step_size = step_size
        self.corr_ring = deque(maxlen=window_size)
        self.samples_step = 0
        self.corr_active = active

    def set_rgb(self, active, ch_indices, window_size=500):
        self.rgb_ch_idx = ch_indices
        self.rgb_rings = [deque(maxlen=window_size) for _ in range(6)]
        self.rgb_active = active


class CorrThread(threading.Thread):
    def __init__(self, i1, i2, job_q, result_q, corr_file, corr_writer, lock):
        super().__init__(daemon=True)
        self.i1 = i1
        self.i2 = i2
        self.job_q = job_q
        self.result_q = result_q
        self.corr_file = corr_file
        self.corr_writer = corr_writer
        self.lock = lock
        self.running = True

    def run(self):
        while self.running:
            try:
                window, t = self.job_q.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                x = np.array([s[self.i1] for s in window if self.i1 < len(s)], dtype=np.float64)
                y = np.array([s[self.i2] for s in window if self.i2 < len(s)], dtype=np.float64)
            except Exception:
                continue

            if len(x) < 2 or len(y) < 2:
                continue

            if np.all(x == x[0]) or np.all(y == y[0]):
                r = 0.0
            else:
                r, _ = spearmanr(x, y)
                if not np.isfinite(r):
                    r = 0.0

            with self.lock:
                if self.corr_writer:
                    self.corr_writer.writerow([f"{t:.6f}", f"{r:.6f}"])
                    self.corr_file.flush()

            try:
                self.result_q.put_nowait((r, t))
            except queue.Full:
                pass

    def stop(self):
        self.running = False


class CorrelationWindow(QWidget):
    MAXLEN = 50

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spearman correlation (online)")
        self.resize(600, 300)

        layout = QVBoxLayout(self)
        self.plot = pg.PlotWidget()
        self.plot.setYRange(-1, 1)
        self.plot.showGrid(x=True, y=True)
        self.plot.setLabel("left", "R")
        self.plot.setLabel("bottom", "Window #")
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()

        self.curve = self.plot.plot(pen=pg.mkPen("y", width=2))
        layout.addWidget(self.plot)

        self._thr_pos = pg.InfiniteLine(angle=0, pen=pg.mkPen('g', width=1, style=Qt.DashLine))
        self._thr_neg = pg.InfiniteLine(angle=0, pen=pg.mkPen('g', width=1, style=Qt.DashLine))
        self.plot.addItem(self._thr_pos)
        self.plot.addItem(self._thr_neg)
        self._thr_pos.setVisible(False)
        self._thr_neg.setVisible(False)

        self._ys = np.full(self.MAXLEN, np.nan, dtype=np.float32)
        self._ptr = 0
        self._cnt = 0
        self._idx = 0

    def add_point(self, r):
        self._ys[self._ptr] = r
        self._ptr = (self._ptr + 1) % self.MAXLEN
        self._cnt = min(self._cnt + 1, self.MAXLEN)
        self._idx += 1
        if self._cnt < self.MAXLEN:
            ys = self._ys[:self._cnt]
            xs = np.arange(self._idx - self._cnt, self._idx, dtype=np.int32)
        else:
            ys = np.roll(self._ys, -self._ptr)
            xs = np.arange(self._idx - self.MAXLEN, self._idx, dtype=np.int32)
        self.curve.setData(xs, ys)

    def set_threshold_lines(self, mode, val1, val2=None):
        if mode == "abs":
            self._thr_pos.setValue(val1)
            self._thr_neg.setValue(-val1)
            self._thr_pos.setVisible(True)
            self._thr_neg.setVisible(True)
        elif mode == "range":
            self._thr_pos.setValue(val2)
            self._thr_neg.setValue(val1)
            self._thr_pos.setVisible(True)
            self._thr_neg.setVisible(True)
        else:
            self._thr_pos.setVisible(False)
            self._thr_neg.setVisible(False)

    def reset(self):
        self._ys[:] = np.nan
        self._ptr = 0
        self._cnt = 0
        self._idx = 0
        self.curve.setData([], [])


class EEGViewer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LSL EEG — realtime + correlations + test mode")
        self.resize(1700, 950)

        self.inlet = None
        self.streams = []
        self.fs = 250
        self.is_test_mode = False

        self.disp_lock = threading.Lock()
        self.disp_buffers = {}

        self.data_thread = None
        self.corr_thread = None

        self.log_file = None
        self.log_writer = None
        self.log_filename = None

        self.corr_active = False
        self.corr_job_q = queue.Queue(maxsize=4)
        self.corr_result_q = queue.Queue()
        self.corr_file = None
        self.corr_writer = None
        self.corr_lock = threading.Lock()
        self.corr_window = None

        self.sound_active = False
        self._tone_path = None
        if winsound is not None:
            import tempfile
            self._tone_tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            self._tone_tmp.write(self._make_tone_wav())
            self._tone_tmp.flush()
            self._tone_tmp.close()
            self._tone_path = self._tone_tmp.name

        self.rgb_active = False
        self.rgb_file = None
        self.rgb_writer = None
        self._rgb_tick_cnt = 0

        self.plots = {}
        self.curves = {}
        self.gains = {}
        self.view_checks = {}
        self.save_checks = {}

        self._build_ui()
        self._setup_timers()
        self.refresh_streams()

    def _build_ui(self):
        main = QHBoxLayout(self)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(430)
        left_panel = QWidget()
        left = QVBoxLayout(left_panel)
        left.setSpacing(6)

        left.addWidget(QLabel("LSL streams"))
        self.stream_list = QListWidget()
        self.stream_list.setMaximumHeight(110)
        left.addWidget(self.stream_list)

        row = QHBoxLayout()
        self.btn_refresh = QPushButton("Refresh")
        self.btn_connect = QPushButton("Connect")
        self.btn_disconnect = QPushButton("Disconnect")
        row.addWidget(self.btn_refresh)
        row.addWidget(self.btn_connect)
        row.addWidget(self.btn_disconnect)
        left.addLayout(row)

        self.stream_info = QLabel("Not connected")
        self.stream_info.setWordWrap(True)
        left.addWidget(self.stream_info)

        self.btn_refresh.clicked.connect(self.refresh_streams)
        self.btn_connect.clicked.connect(self.connect_stream)
        self.btn_disconnect.clicked.connect(self.disconnect_stream)

        display_box = QGroupBox("Display and save")
        dl = QVBoxLayout(display_box)

        gain_row = QHBoxLayout()
        gain_row.addWidget(QLabel("Global gain"))
        self.global_gain = QDoubleSpinBox()
        self.global_gain.setRange(0.1, 1000.0)
        self.global_gain.setValue(1.0)
        self.global_gain.setSingleStep(0.1)
        gain_row.addWidget(self.global_gain)

        self.btn_show_all = QPushButton("Show all")
        self.btn_hide_all = QPushButton("Hide all")
        gain_row.addWidget(self.btn_show_all)
        gain_row.addWidget(self.btn_hide_all)
        dl.addLayout(gain_row)

        self.save_all_check = QCheckBox("Save all channels to file")
        self.save_all_check.setChecked(True)
        dl.addWidget(self.save_all_check)

        grid = QGridLayout()
        grid.addWidget(QLabel("Channel"), 0, 0)
        grid.addWidget(QLabel("Show"), 0, 1)
        grid.addWidget(QLabel("Save"), 0, 2)
        grid.addWidget(QLabel("Gain"), 0, 3)
        for i, ch in enumerate(CHANNEL_NAMES, start=1):
            name_lbl = QLabel(ch)
            show_cb = QCheckBox()
            show_cb.setChecked(True)
            save_cb = QCheckBox()
            save_cb.setChecked(True)
            gain = QDoubleSpinBox()
            gain.setRange(0.1, 1000.0)
            gain.setValue(1.0)
            gain.setSingleStep(0.1)
            self.view_checks[ch] = show_cb
            self.save_checks[ch] = save_cb
            self.gains[ch] = gain
            grid.addWidget(name_lbl, i, 0)
            grid.addWidget(show_cb, i, 1)
            grid.addWidget(save_cb, i, 2)
            grid.addWidget(gain, i, 3)
        dl.addLayout(grid)
        left.addWidget(display_box)

        self.btn_show_all.clicked.connect(lambda: self._set_all_views(True))
        self.btn_hide_all.clicked.connect(lambda: self._set_all_views(False))

        corr_box = QGroupBox("Spearman (2 channels, online)")
        cl = QVBoxLayout(corr_box)
        cl.addWidget(QLabel("Channel 1"))
        self.ch1 = QComboBox(); self.ch1.addItems(CHANNEL_NAMES)
        cl.addWidget(self.ch1)
        cl.addWidget(QLabel("Channel 2"))
        self.ch2 = QComboBox(); self.ch2.addItems(CHANNEL_NAMES); self.ch2.setCurrentIndex(1)
        cl.addWidget(self.ch2)
        cl.addWidget(QLabel("Window (samples)"))
        self.win = QSpinBox(); self.win.setRange(50, 5000); self.win.setValue(500)
        cl.addWidget(self.win)
        cl.addWidget(QLabel("Step (samples)"))
        self.step = QSpinBox(); self.step.setRange(1, 2000); self.step.setValue(50)
        cl.addWidget(self.step)

        sg = QGroupBox("Sound condition")
        sl = QVBoxLayout(sg)
        sl.addWidget(QLabel("Mode"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Threshold  |r| > T", "Range  r in [min, max]"])
        sl.addWidget(self.mode_combo)
        self.invert_check = QCheckBox("Invert condition")
        sl.addWidget(self.invert_check)
        sl.addWidget(QLabel("Threshold T"))
        self.thr = QDoubleSpinBox(); self.thr.setRange(0, 1); self.thr.setValue(0.7); self.thr.setSingleStep(0.05)
        sl.addWidget(self.thr)
        sl.addWidget(QLabel("Range min"))
        self.range_min = QDoubleSpinBox(); self.range_min.setRange(-1, 1); self.range_min.setValue(-0.3); self.range_min.setSingleStep(0.05)
        sl.addWidget(self.range_min)
        sl.addWidget(QLabel("Range max"))
        self.range_max = QDoubleSpinBox(); self.range_max.setRange(-1, 1); self.range_max.setValue(0.8); self.range_max.setSingleStep(0.05)
        sl.addWidget(self.range_max)
        cl.addWidget(sg)

        self.btn_start_corr = QPushButton("Start correlation")
        self.btn_stop_corr = QPushButton("Stop correlation")
        self.btn_test_sound = QPushButton("Test sound")
        self.indicator = QLabel("●")
        self.indicator.setStyleSheet("font-size:24px; color:gray;")
        self.btn_offline = QPushButton("Offline correlations from log")
        cl.addWidget(self.btn_start_corr)
        cl.addWidget(self.btn_stop_corr)
        cl.addWidget(self.btn_test_sound)
        cl.addWidget(self.indicator)
        cl.addWidget(self.btn_offline)
        left.addWidget(corr_box)

        self.btn_start_corr.clicked.connect(self.start_correlation)
        self.btn_stop_corr.clicked.connect(self.stop_correlation)
        self.btn_test_sound.clicked.connect(self.test_sound)
        self.btn_offline.clicked.connect(self.load_offline_file)

        rgb_box = QGroupBox("RGB Spearman (6 channels)")
        rl = QVBoxLayout(rgb_box)
        self.rgb_ch = []
        for i in range(6):
            cb = QComboBox(); cb.addItems(CHANNEL_NAMES)
            if i < N_CH:
                cb.setCurrentIndex(i)
            self.rgb_ch.append(cb)
            rl.addWidget(QLabel(f"Channel {i+1}"))
            rl.addWidget(cb)
        self.btn_rgb_start = QPushButton("Start RGB")
        self.btn_rgb_stop = QPushButton("Stop RGB")
        rl.addWidget(self.btn_rgb_start)
        rl.addWidget(self.btn_rgb_stop)
        self.rgb_bar = QLabel()
        self.rgb_bar.setFixedHeight(25)
        self.rgb_bar.setStyleSheet("background-color:black;")
        rl.addWidget(self.rgb_bar)
        left.addWidget(rgb_box)

        self.btn_rgb_start.clicked.connect(self.start_rgb)
        self.btn_rgb_stop.clicked.connect(self.stop_rgb)

        left.addStretch()
        left_scroll.setWidget(left_panel)
        main.addWidget(left_scroll)

        self.plot_widget = GraphicsLayoutWidget()
        main.addWidget(self.plot_widget, stretch=1)

    def _setup_timers(self):
        self.draw_timer = QTimer()
        self.draw_timer.timeout.connect(self._gui_tick)
        self.draw_timer.start(1000 // GUI_FPS)

    def _gui_tick(self):
        self._redraw_plots()
        self._process_corr_results()

    def _set_all_views(self, state):
        for cb in self.view_checks.values():
            cb.setChecked(state)

    def _selected_save_indices(self):
        if self.save_all_check.isChecked():
            return list(range(N_CH))
        idx = [i for i, ch in enumerate(CHANNEL_NAMES) if self.save_checks[ch].isChecked()]
        return idx if idx else list(range(N_CH))

    def _redraw_plots(self):
        if not self.plots:
            return
        with self.disp_lock:
            snapshots = {ch: list(self.disp_buffers[ch]) for ch in CHANNEL_NAMES if ch in self.disp_buffers}
        gg = self.global_gain.value()
        for ch, data_list in snapshots.items():
            plot = self.plots[ch]
            visible = self.view_checks[ch].isChecked()
            plot.setVisible(visible)
            if not visible or not data_list:
                continue
            arr = np.asarray(data_list, dtype=np.float32) * gg * self.gains[ch].value()
            self.curves[ch].setData(arr)

    def _process_corr_results(self):
        last_r = None
        while True:
            try:
                r, _ = self.corr_result_q.get_nowait()
                last_r = r
                if self.corr_window:
                    self.corr_window.add_point(r)
            except queue.Empty:
                break

        if last_r is not None:
            cond = self._check_sound_condition(last_r)
            self.indicator.setStyleSheet(f"font-size:24px; color:{'lime' if cond else 'gray'};")
            self._apply_sound(cond)

    def refresh_streams(self):
        self.stream_list.clear()
        self.streams = [None]
        self.stream_list.addItem(TEST_STREAM_LABEL)
        for s in resolve_streams():
            self.streams.append(s)
            self.stream_list.addItem(f"{s.name()} | {s.channel_count()} ch | {s.nominal_srate()} Hz")
        self.stream_list.setCurrentRow(0)

    def connect_stream(self):
        idx = self.stream_list.currentRow()
        if idx < 0:
            QMessageBox.warning(self, "LSL", "Select a stream first")
            return

        self.disconnect_stream()
        info = self.streams[idx]
        if info is None:
            self.is_test_mode = True
            self.fs = 250
            self.inlet = TestInlet(fs=self.fs, n_ch=N_CH)
            self.stream_info.setText(f"Connected: test mode, {N_CH} channels, {self.fs} Hz")
        else:
            self.is_test_mode = False
            self.inlet = StreamInlet(info, max_buflen=2)
            srate = info.nominal_srate()
            self.fs = int(srate) if srate and srate > 0 else 250
            self.stream_info.setText(
                f"Connected: {info.name()}, {info.channel_count()} channels, {info.nominal_srate()} Hz"
            )

        self._setup_plots()
        self._start_log()
        self._start_data_thread()

    def disconnect_stream(self):
        self.stop_correlation()
        self.stop_rgb()
        self._stop_data_thread()
        self.inlet = None
        self._stop_log()
        self.stream_info.setText("Not connected")

    def _setup_plots(self):
        self.plot_widget.clear()
        self.plots.clear()
        self.curves.clear()
        disp_size = max(int(self.fs * DISPLAY_SEC), 256)
        with self.disp_lock:
            self.disp_buffers.clear()
            for ch in CHANNEL_NAMES:
                self.disp_buffers[ch] = deque(maxlen=disp_size)
        first_plot = None
        for i, ch in enumerate(CHANNEL_NAMES):
            p = self.plot_widget.addPlot(row=i, col=0)
            p.setLabel("left", ch)
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()
            if first_plot is None:
                first_plot = p
            else:
                p.setXLink(first_plot)
            c = p.plot(pen=pg.mkPen(ch_color(i), width=1))
            self.plots[ch] = p
            self.curves[ch] = c

    def _start_data_thread(self):
        while not self.corr_job_q.empty():
            try:
                self.corr_job_q.get_nowait()
            except queue.Empty:
                break
        self.data_thread = DataThread(
            inlet=self.inlet,
            fs=self.fs,
            log_file=self.log_file,
            log_writer=self.log_writer,
            disp_lock=self.disp_lock,
            disp_buffers=self.disp_buffers,
            corr_job_q=self.corr_job_q,
            save_indices=self._selected_save_indices(),
        )
        self.data_thread.start()

    def _stop_data_thread(self):
        if self.data_thread:
            self.data_thread.stop()
            self.data_thread.join(timeout=1.0)
            self.data_thread = None

    def _start_log(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode = "test" if self.is_test_mode else "lsl"
        self.log_filename = f"log_{mode}_{ts}.csv"
        save_indices = self._selected_save_indices()
        header = ["timestamp"] + [CHANNEL_NAMES[i] for i in save_indices]
        self.log_file = open(self.log_filename, "w", newline="", buffering=65536)
        self.log_writer = csv.writer(self.log_file)
        self.log_writer.writerow(header)
        print("Log started:", self.log_filename)

    def _stop_log(self):
        if self.log_file:
            self.log_file.flush()
            self.log_file.close()
            self.log_file = None
            self.log_writer = None
            print("Log stopped")

    def start_correlation(self):
        if not self.inlet or not self.data_thread:
            QMessageBox.warning(self, "LSL", "Not connected!")
            return

        win = self.win.value()
        stp = self.step.value()
        ch1 = self.ch1.currentText()
        ch2 = self.ch2.currentText()
        i1 = CHANNEL_NAMES.index(ch1)
        i2 = CHANNEL_NAMES.index(ch2)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"corr_{ch1}_{ch2}_win{win}_step{stp}_{ts}.csv"
        self.corr_file = open(fname, "w", newline="", buffering=8192)
        self.corr_writer = csv.writer(self.corr_file)
        self.corr_writer.writerow(["timestamp", f"spearman_{ch1}_{ch2}"])

        while not self.corr_job_q.empty():
            try:
                self.corr_job_q.get_nowait()
            except queue.Empty:
                break
        while not self.corr_result_q.empty():
            try:
                self.corr_result_q.get_nowait()
            except queue.Empty:
                break

        if self.corr_thread and self.corr_thread.is_alive():
            self.corr_thread.stop()
            self.corr_thread.join(timeout=0.5)

        self.corr_thread = CorrThread(
            i1=i1, i2=i2,
            job_q=self.corr_job_q,
            result_q=self.corr_result_q,
            corr_file=self.corr_file,
            corr_writer=self.corr_writer,
            lock=self.corr_lock,
        )
        self.corr_thread.start()
        self.data_thread.set_corr(True, win, stp)
        self.corr_active = True

        if self.corr_window is None:
            self.corr_window = CorrelationWindow()
        self.corr_window.reset()
        if self.mode_combo.currentIndex() == 0:
            self.corr_window.set_threshold_lines("abs", self.thr.value())
        else:
            self.corr_window.set_threshold_lines("range", self.range_min.value(), self.range_max.value())
        self.corr_window.show()
        self.corr_window.raise_()
        self.indicator.setStyleSheet("font-size:24px; color:gray;")
        print(f"Correlation started: {ch1} vs {ch2} win={win} step={stp}")

    def stop_correlation(self):
        self.corr_active = False
        if self.data_thread:
            self.data_thread.set_corr(False)
        if self.corr_thread:
            self.corr_thread.stop()
            self.corr_thread.join(timeout=0.5)
            self.corr_thread = None
        self._apply_sound(False)
        with self.corr_lock:
            if self.corr_file:
                self.corr_file.flush()
                self.corr_file.close()
                self.corr_file = None
                self.corr_writer = None
        if self.corr_window:
            self.corr_window.close()
            self.corr_window = None
        self.indicator.setStyleSheet("font-size:24px; color:gray;")

    def _check_sound_condition(self, r):
        mode = self.mode_combo.currentIndex()
        invert = self.invert_check.isChecked()
        cond = (abs(r) > self.thr.value()) if mode == 0 else (self.range_min.value() <= r <= self.range_max.value())
        return (not cond) if invert else cond

    @staticmethod
    def _make_tone_wav(freq=1000, duration_ms=1000, sample_rate=44100):
        import struct
        n = int(sample_rate * duration_ms / 1000)
        pcm = b''
        for i in range(n):
            v = int(0.5 * 32767 * math.sin(2 * math.pi * freq * i / sample_rate))
            pcm += struct.pack('<h', v)
        sz = len(pcm)
        hdr = struct.pack('<4sI4s4sIHHIIHH4sI',
            b'RIFF', 36 + sz, b'WAVE',
            b'fmt ', 16, 1, 1,
            sample_rate, sample_rate * 2, 2, 16,
            b'data', sz)
        return hdr + pcm

    def _apply_sound(self, should_play):
        if winsound is None or self._tone_path is None:
            return
        if should_play and not self.sound_active:
            self.sound_active = True
            winsound.PlaySound(self._tone_path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
        elif not should_play and self.sound_active:
            self.sound_active = False
            winsound.PlaySound(None, winsound.SND_PURGE)

    def test_sound(self):
        if winsound is None or self._tone_path is None:
            QMessageBox.information(self, "Sound", "winsound is available only on Windows.")
            return
        winsound.PlaySound(self._tone_path, winsound.SND_FILENAME | winsound.SND_ASYNC)

    def start_rgb(self):
        if not self.data_thread:
            QMessageBox.warning(self, "LSL", "Not connected!")
            return
        w = self.win.value()
        idx = [CHANNEL_NAMES.index(cb.currentText()) for cb in self.rgb_ch]
        self.data_thread.set_rgb(True, idx, w)
        self.rgb_active = True
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"rgb_win{w}_step{self.step.value()}_{ts}.csv"
        self.rgb_file = open(fname, "w", newline="", buffering=8192)
        self.rgb_writer = csv.writer(self.rgb_file)
        self.rgb_writer.writerow(["tick", "R", "G", "B"])
        self._rgb_tick_cnt = 0
        self._rgb_timer = QTimer()
        self._rgb_timer.timeout.connect(self._compute_rgb_tick)
        self._rgb_timer.start(200)

    def stop_rgb(self):
        self.rgb_active = False
        if hasattr(self, '_rgb_timer') and self._rgb_timer is not None:
            self._rgb_timer.stop()
        if self.data_thread:
            self.data_thread.set_rgb(False, [], 0)
        if self.rgb_file:
            self.rgb_file.flush()
            self.rgb_file.close()
            self.rgb_file = None
            self.rgb_writer = None
        self.rgb_bar.setStyleSheet("background-color:black;")

    def _compute_rgb_tick(self):
        if not self.data_thread or not self.rgb_active:
            return
        w = self.win.value()
        rings = self.data_thread.rgb_rings
        if any(len(rb) < w for rb in rings):
            return
        rgb_vals = []
        for i in range(0, 6, 2):
            x = np.array(rings[i], dtype=np.float64)[-w:]
            y = np.array(rings[i + 1], dtype=np.float64)[-w:]
            if np.all(x == x[0]) or np.all(y == y[0]):
                rv = 0.0
            else:
                rv, _ = spearmanr(x, y)
                if not np.isfinite(rv):
                    rv = 0.0
            rgb_vals.append(abs(rv))
        R = int(np.clip(rgb_vals[0], 0, 1) * 255)
        G = int(np.clip(rgb_vals[1], 0, 1) * 255)
        B = int(np.clip(rgb_vals[2], 0, 1) * 255)
        self.rgb_bar.setStyleSheet(f"background-color: rgb({R},{G},{B});")
        if self.rgb_writer:
            self.rgb_writer.writerow([self._rgb_tick_cnt, rgb_vals[0], rgb_vals[1], rgb_vals[2]])
        self._rgb_tick_cnt += 1

    def load_offline_file(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select log file", "", "CSV/Text (*.csv *.txt)")
        if not fname:
            return
        try:
            data = np.loadtxt(fname, delimiter=',', skiprows=1)
        except Exception:
            try:
                data = np.loadtxt(fname, skiprows=1)
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))
                return
        if data.ndim == 1 or data.shape[0] < 2:
            QMessageBox.critical(self, "Error", "Not enough rows.")
            return
        sig = data[:, 1:]
        n_ch = sig.shape[1]
        names = CHANNEL_NAMES[:n_ch]
        w = self.win.value()
        stp = self.step.value()
        out = fname.rsplit('.', 1)[0] + '_offline_corr.csv'
        with open(out, 'w', newline='') as f:
            writer = csv.writer(f)
            hdr = ['window'] + [f"{names[i]}_{names[j]}" for i in range(n_ch) for j in range(i + 1, n_ch)]
            writer.writerow(hdr)
            idx = 0
            row = 0
            while idx + w <= sig.shape[0]:
                vals = []
                for i in range(n_ch):
                    for j in range(i + 1, n_ch):
                        x, y = sig[idx:idx+w, i], sig[idx:idx+w, j]
                        if np.all(x == x[0]) or np.all(y == y[0]):
                            rv = 0.0
                        else:
                            rv, _ = spearmanr(x, y)
                            if not np.isfinite(rv):
                                rv = 0.0
                        vals.append(rv)
                writer.writerow([row] + vals)
                idx += stp
                row += 1
        QMessageBox.information(self, "Done", f"Saved:\n{out}")

    def closeEvent(self, event):
        self.stop_correlation()
        self._stop_data_thread()
        self._stop_log()
        self.stop_rgb()
        try:
            import os
            if self._tone_path:
                os.unlink(self._tone_path)
        except Exception:
            pass
        event.accept()


def main():
    app = QApplication(sys.argv)
    w = EEGViewer()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
