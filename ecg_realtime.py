#!/usr/bin/env python3
"""
=============================================================================
 Real-time ECG Motion Artefact Reduction — Python Host
 Hardware  : Arduino Uno + AD8232 + MPU6050
 Algorithm : LMS Adaptive Filter (multi-axis accelerometer reference)
 Requires  : pip install pyserial numpy scipy matplotlib
=============================================================================

 Usage
 -----
   python ecg_realtime.py                   # auto-detect port
   python ecg_realtime.py --port COM3       # Windows
   python ecg_realtime.py --port /dev/ttyUSB0   # Linux
   python ecg_realtime.py --port /dev/cu.usbmodem14101   # macOS
   python ecg_realtime.py --algo rls        # Use RLS instead of LMS

 Output
 ------
   Live 4-panel Matplotlib window + continuous CSV log (ecg_log.csv)
=============================================================================
"""

import argparse
import csv
import sys
import time
import threading
import queue
from collections import deque

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import serial
import serial.tools.list_ports
from scipy.signal import butter, lfilter, iirnotch, find_peaks

# ─────────────────────────────────────────────
#  Configuration — edit these as needed
# ─────────────────────────────────────────────
BAUD_RATE       = 115200
ZOOM_SECONDS    = 2.0          # Seconds for zoomed clean ECG view
SAMPLE_RATE_HZ  = 250          # Must match Arduino SAMPLE_PERIOD_US
DISPLAY_SECONDS = 6            # Seconds of data shown in rolling window
BUFFER_SIZE     = SAMPLE_RATE_HZ * DISPLAY_SECONDS

# LMS parameters
LMS_MU          = 0.01         # Step size  (0.001 – 0.05)
LMS_ORDER       = 32           # Filter taps (8 – 64)

# RLS parameters
RLS_LAMBDA      = 0.98         # Forgetting factor (0.95 – 0.999)
RLS_DELTA       = 100.0        # Initial P matrix diagonal

# Pre-filter (applied to raw ECG before LMS)
HIGHPASS_HZ     = 0.5          # Remove baseline wander
NOTCH_HZ        = 50.0         # Remove power-line interference (50/60 Hz)

# ADC reference
ADC_MAX         = 1023.0
ADC_VREF        = 3.3          # Volts (Arduino 3.3V rail via AD8232)
ADC_MV_SCALE    = (ADC_VREF / ADC_MAX) * 1000.0   # -> millivolts


# ─────────────────────────────────────────────
#  Adaptive Filter Classes
# ─────────────────────────────────────────────
class LMSFilter:
    
    def __init__(self, order: int, mu: float, n_ref_axes: int = 3):
        self.order  = order
        self.mu     = mu
        n           = order * n_ref_axes
        self.w      = np.zeros(n)           # Filter coefficients
        self.x_buf  = np.zeros(n)           # Reference history buffer

    def update(self, d: float, ref: np.ndarray) -> float:
        #Process one sample. ref shape: (n_axes,)
        # Shift and insert new reference samples
        n_ax = len(ref)
        self.x_buf = np.roll(self.x_buf, n_ax)
        self.x_buf[:n_ax] = ref

        # Estimate noise
        y = np.dot(self.w, self.x_buf)
        e = d - y                           # Error = cleaned signal

        # Weight update  w(n+1) = w(n) + 2μ·e·x
        self.w += 2.0 * self.mu * e * self.x_buf
        return e

    def reset(self):
        self.w[:]     = 0.0
        self.x_buf[:] = 0.0


class RLSFilter:
    
    #Recursive Least Squares adaptive filter.
    #Faster convergence than LMS at higher computational cost.
    
    def __init__(self, order: int, lam: float, delta: float, n_ref_axes: int = 3):
        self.order  = order
        self.lam    = lam
        n           = order * n_ref_axes
        self.w      = np.zeros(n)
        self.P      = np.eye(n) * delta     # Inverse correlation matrix
        self.x_buf  = np.zeros(n)

    def update(self, d: float, ref: np.ndarray) -> float:
        n_ax = len(ref)
        self.x_buf = np.roll(self.x_buf, n_ax)
        self.x_buf[:n_ax] = ref

        x = self.x_buf
        Px      = self.P @ x
        denom   = self.lam + x @ Px
        k       = Px / denom               # Kalman gain
        y       = np.dot(self.w, x)
        e       = d - y
        self.w += k * e
        self.P  = (self.P - np.outer(k, x @ self.P)) / self.lam
        return e

    def reset(self):
        n = len(self.w)
        self.w[:] = 0.0
        self.P    = np.eye(n) * 100.0


# ─────────────────────────────────────────────
#  Pre-filter (Butterworth + Notch)
# ─────────────────────────────────────────────
def build_filters(fs: float):
    nyq = fs / 2.0
    # High-pass 0.5 Hz — removes baseline wander
    b_hp, a_hp = butter(2, HIGHPASS_HZ / nyq, btype='high')
    # Notch 50 Hz — power-line
    b_notch, a_notch = iirnotch(NOTCH_HZ / nyq, Q=30)
    return (b_hp, a_hp), (b_notch, a_notch)


class StreamingFilter:
    #Applies IIR filter sample-by-sample via direct form II transposed.
    def __init__(self, b, a):
        self.b = b
        self.a = a
        self.z = np.zeros(max(len(b), len(a)) - 1)

    def step(self, x: float) -> float:
        from scipy.signal import lfilter_zi
        y, self.z = lfilter(self.b, self.a, [x], zi=self.z)
        return float(y[0])


# ─────────────────────────────────────────────
#  SNR utility
# ─────────────────────────────────────────────
def compute_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    #Estimate SNR in dB. signal = clean, noise = artefact.
    ps = np.mean(signal ** 2)
    pn = np.mean(noise ** 2)
    if pn < 1e-12:
        return 99.0
    return 10.0 * np.log10(ps / pn)


# ─────────────────────────────────────────────
#  Serial port auto-detect
# ─────────────────────────────────────────────
def find_arduino_port() -> str:
    ports = serial.tools.list_ports.comports()
    for p in ports:
        desc = (p.description or '').lower()
        if any(k in desc for k in ['arduino', 'ch340', 'ftdi', 'usb serial', 'usbmodem']):
            return p.device
    if ports:
        print(f"[WARN] Could not auto-detect Arduino. Using first port: {ports[0].device}")
        return ports[0].device
    raise RuntimeError("No serial port found. Connect Arduino and try --port /dev/XXX")


# ─────────────────────────────────────────────
#  Data acquisition thread
# ─────────────────────────────────────────────
class DataThread(threading.Thread):
    def __init__(self, port: str, data_queue: queue.Queue, log_path: str):
        super().__init__(daemon=True)
        self.port       = port
        self.q          = data_queue
        self.log_path   = log_path
        self._stop      = threading.Event()

    def run(self):
        try:
            ser = serial.Serial(self.port, BAUD_RATE, timeout=2.0)
        except serial.SerialException as e:
            print(f"[ERROR] Cannot open {self.port}: {e}")
            sys.exit(1)

        print(f"[INFO] Serial open: {self.port} @ {BAUD_RATE} baud")
        time.sleep(2.0)     # Wait for Arduino reset after DTR

        with open(self.log_path, 'w', newline='') as csvf:
            writer = csv.writer(csvf)
            writer.writerow(['timestamp_s', 'ecg_raw', 'ecg_mv',
                             'accel_x', 'accel_y', 'accel_z', 'leads_ok'])
            t0 = time.time()

            while not self._stop.is_set():
                try:
                    line = ser.readline().decode('ascii', errors='replace').strip()
                except Exception:
                    continue

                if not line or line.startswith('#'):
                    continue

                parts = line.split(',')
                if len(parts) != 5:
                    continue

                try:
                    ecg_raw  = int(parts[0])
                    ax       = float(parts[1])
                    ay       = float(parts[2])
                    az       = float(parts[3])
                    leads_ok = int(parts[4])
                except ValueError:
                    continue

                ecg_mv = ecg_raw * ADC_MV_SCALE
                ts     = time.time() - t0

                try:
                    self.q.put((ecg_raw, ecg_mv, ax, ay, az, leads_ok), block=False)
                except queue.Full:
                    # Queue is full because the plot update is not consuming fast enough.
                    # Drop this sample for display only, but still log it.
                    pass

                writer.writerow([f'{ts:.4f}', ecg_raw, f'{ecg_mv:.4f}',
                                  f'{ax:.4f}', f'{ay:.4f}', f'{az:.4f}', leads_ok])

        ser.close()

    def stop(self):
        self._stop.set()


# ─────────────────────────────────────────────
#  Main application
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='ECG Motion Artefact Reduction')
    parser.add_argument('--port',  default=None, help='Serial port (auto-detect if omitted)')
    parser.add_argument('--algo',  default='lms', choices=['lms', 'rls'],
                        help='Adaptive filter algorithm (default: lms)')
    parser.add_argument('--mu',    type=float, default=LMS_MU, help='LMS step size')
    parser.add_argument('--order', type=int,   default=LMS_ORDER, help='Filter order (taps)')
    parser.add_argument('--log',   default='ecg_log.csv', help='Output CSV log path')
    parser.add_argument('--demo',  action='store_true',
                        help='Run without hardware (synthetic ECG + motion)')
    args = parser.parse_args()

    # ── Build filters ──────────────────────────────────────────
    (b_hp, a_hp), (b_notch, a_notch) = build_filters(SAMPLE_RATE_HZ)
    filt_hp    = StreamingFilter(b_hp, a_hp)
    filt_notch = StreamingFilter(b_notch, a_notch)

    if args.algo == 'rls':
        adaptive = RLSFilter(args.order, RLS_LAMBDA, RLS_DELTA)
        print(f"[INFO] Using RLS (order={args.order}, λ={RLS_LAMBDA})")
    else:
        adaptive = LMSFilter(args.order, args.mu)
        print(f"[INFO] Using LMS (order={args.order}, μ={args.mu})")

    # ── Rolling buffers ────────────────────────────────────────
    buf_raw    = deque([0.0] * BUFFER_SIZE, maxlen=BUFFER_SIZE)
    buf_filt   = deque([0.0] * BUFFER_SIZE, maxlen=BUFFER_SIZE)
    buf_ax     = deque([0.0] * BUFFER_SIZE, maxlen=BUFFER_SIZE)
    buf_ay     = deque([0.0] * BUFFER_SIZE, maxlen=BUFFER_SIZE)
    buf_az     = deque([0.0] * BUFFER_SIZE, maxlen=BUFFER_SIZE)

    # ── Demo mode (no hardware) ────────────────────────────────
    demo_t    = [0.0]
    data_q    = queue.Queue(maxsize=2000)

    if args.demo:
        print("[INFO] DEMO MODE — synthetic ECG + simulated motion")
        def demo_feeder():
            dt = 1.0 / SAMPLE_RATE_HZ
            while True:
                t = demo_t[0]; demo_t[0] += dt
                phase = (t % (60/72)) / (60/72)
                # Synthetic QRS
                ecg_clean = (1.8 * np.exp(-((phase-0.34)*60)**2) +
                             0.35 * np.exp(-((phase-0.68)*12)**2) -
                             0.15 * np.exp(-((phase-0.29)*100)**2) -
                             0.20 * np.exp(-((phase-0.39)*100)**2))
                motion = (0.4*np.sin(2*np.pi*1.1*t) + 0.25*np.sin(2*np.pi*2.3*t+0.7))
                noise  = 0.03 * np.random.randn()
                ecg_mv = (ecg_clean + motion + noise) * 800 + 1650
                ax     = 0.31 + 0.4*np.sin(2*np.pi*1.1*t)
                ay     = 0.19 + 0.3*np.sin(2*np.pi*2.3*t+0.7)
                az     = 0.95 + 0.1*np.sin(2*np.pi*0.5*t)
                data_q.put((int(ecg_mv/ADC_MV_SCALE), ecg_mv, ax, ay, az, 1), block=False)
                time.sleep(dt)
        threading.Thread(target=demo_feeder, daemon=True).start()
    else:
        port = args.port or find_arduino_port()
        acq  = DataThread(port, data_q, args.log)
        acq.start()

    # ── Matplotlib setup ───────────────────────────────────────
    matplotlib.rcParams.update({
        'font.family': 'monospace',
        'axes.facecolor': '#0d1117',
        'figure.facecolor': '#0d1117',
        'axes.edgecolor': '#30363d',
        'axes.labelcolor': '#8b949e',
        'xtick.color': '#8b949e',
        'ytick.color': '#8b949e',
        'grid.color': '#21262d',
        'grid.linewidth': 0.5,
        'text.color': '#c9d1d9',
    })

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle('Real-time ECG Motion Artefact Reduction  ·  AD8232 + MPU6050 + LMS',
                 fontsize=11, color='#c9d1d9', y=0.98)
    gs = GridSpec(4, 2, figure=fig, hspace=0.40, wspace=0.35,
                  left=0.07, right=0.97, top=0.93, bottom=0.05)

    ax_ecg  = fig.add_subplot(gs[0, :])    # Full-width ECG trace
    ax_accel= fig.add_subplot(gs[1, 0])    # Accelerometer traces
    ax_psd  = fig.add_subplot(gs[1, 1])    # Power spectral density
    ax_coef = fig.add_subplot(gs[2, 0])    # LMS coefficients
    ax_noise_zoom = fig.add_subplot(gs[2, 1])  # Noise ECG zoom

    t_axis  = np.linspace(-DISPLAY_SECONDS, 0, BUFFER_SIZE)

    # ECG panel
    ax_ecg.set_title('ECG Signal', fontsize=9, loc='left', color='#8b949e')
    ln_raw,  = ax_ecg.plot(t_axis, list(buf_raw),  color='#f85149', lw=0.8,
                            alpha=0.6, label='Noisy ECG (raw)')
    ln_filt, = ax_ecg.plot(t_axis, list(buf_filt), color='#3fb950', lw=1.2,
                            label='Filtered ECG (LMS)')
    ax_ecg.set_ylabel('mV', fontsize=8)
    ax_ecg.set_xlabel('Time (s)', fontsize=8)
    ax_ecg.legend(fontsize=7, loc='upper right', facecolor='#161b22', edgecolor='#30363d')
    ax_ecg.grid(True)
    leads_text = ax_ecg.text(0.01, 0.95, 'LEADS OK', transform=ax_ecg.transAxes,
                              fontsize=8, color='#3fb950', va='top')

    # Accelerometer panel
    ax_accel.set_title('Accelerometer (reference noise)', fontsize=9, loc='left', color='#8b949e')
    ln_ax, = ax_accel.plot(t_axis, list(buf_ax), color='#f85149', lw=0.7, label='X')
    ln_ay, = ax_accel.plot(t_axis, list(buf_ay), color='#58a6ff', lw=0.7, label='Y')
    ln_az, = ax_accel.plot(t_axis, list(buf_az), color='#d2a8ff', lw=0.7, label='Z')
    ax_accel.set_ylabel('Acceleration (g)', fontsize=8)
    ax_accel.set_xlabel('Time (s)', fontsize=8)
    ax_accel.legend(fontsize=7, loc='upper right', facecolor='#161b22', edgecolor='#30363d')
    ax_accel.grid(True)

    # PSD panel
    ax_psd.set_title('Power spectral density', fontsize=9, loc='left', color='#8b949e')
    freqs_init = np.fft.rfftfreq(BUFFER_SIZE, 1/SAMPLE_RATE_HZ)
    ln_psd_raw,  = ax_psd.semilogy(freqs_init, np.ones_like(freqs_init),
                                    color='#f85149', lw=0.8, alpha=0.6, label='Raw')
    ln_psd_filt, = ax_psd.semilogy(freqs_init, np.ones_like(freqs_init),
                                    color='#3fb950', lw=0.8, label='Filtered')
    ax_psd.set_xlabel('Frequency (Hz)', fontsize=8)
    ax_psd.set_ylabel('PSD (dBV²/Hz)', fontsize=8)
    ax_psd.set_xlim(0, SAMPLE_RATE_HZ // 2)
    ax_psd.legend(fontsize=7, loc='upper right', facecolor='#161b22', edgecolor='#30363d')
    ax_psd.grid(True, which='both')

    # Coefficient panel
    ax_coef.set_title(f'{args.algo.upper()} filter coefficients (w)', fontsize=9,
                       loc='left', color='#8b949e')
    coef_x   = np.arange(adaptive.w.shape[0]) if hasattr(adaptive, 'w') else np.arange(args.order)
    bar_coef = ax_coef.bar(coef_x, np.zeros(len(coef_x)),
                            color='#58a6ff', width=0.8, alpha=0.7)
    ax_coef.set_ylabel('Weight value', fontsize=8)
    ax_coef.set_xlabel('Tap index', fontsize=8)
    ax_coef.set_xlim(-1, len(coef_x))
    ax_coef.grid(True, axis='y')

    ax_noise_zoom.set_title('Zoomed noise ECG (artifact)', fontsize=9, loc='left', color='#8b949e')
    ln_noise_zoom, = ax_noise_zoom.plot(np.linspace(-ZOOM_SECONDS, 0, int(SAMPLE_RATE_HZ * ZOOM_SECONDS)),
                                        np.zeros(int(SAMPLE_RATE_HZ * ZOOM_SECONDS)),
                                        color='#f85149', lw=1.0, label='Noise ECG')
    ax_noise_zoom.set_ylabel('mV', fontsize=8)
    ax_noise_zoom.set_xlabel('Time (s)', fontsize=8)
    ax_noise_zoom.set_xlim(-ZOOM_SECONDS, 0)
    ax_noise_zoom.legend(fontsize=7, loc='upper right', facecolor='#161b22', edgecolor='#30363d')
    ax_noise_zoom.grid(True)

    # Zoomed clean ECG panel
    ax_zoom = fig.add_subplot(gs[3, :])
    zoom_len = int(SAMPLE_RATE_HZ * ZOOM_SECONDS)
    t_zoom   = np.linspace(-ZOOM_SECONDS, 0, zoom_len)
    ax_zoom.set_title('Zoomed clean ECG (latest 1.2 s)', fontsize=9, loc='left', color='#8b949e')
    ln_zoom_raw,  = ax_zoom.plot(t_zoom, np.zeros_like(t_zoom), color='#8b949e', lw=0.7,
                                 alpha=0.35, label='Raw ECG')
    ln_zoom_filt, = ax_zoom.plot(t_zoom, np.zeros_like(t_zoom), color='#3fb950', lw=1.1,
                                 label='Clean ECG')
    peaks_scatter = ax_zoom.scatter([], [], color='#f85149', s=28, zorder=3,
                                    label='R peaks', marker='o')
    ax_zoom.set_ylabel('mV', fontsize=8)
    ax_zoom.set_xlabel('Time (s)', fontsize=8)
    ax_zoom.set_xlim(-ZOOM_SECONDS, 0)
    ax_zoom.legend(fontsize=7, loc='upper right', facecolor='#161b22', edgecolor='#30363d')
    ax_zoom.grid(True)
    zoom_pause_text = ax_zoom.text(0.02, 0.95, 'Zoom: RUNNING (press p)',
                                   transform=ax_zoom.transAxes, fontsize=8,
                                   color='#c9d1d9', va='top')

    zoom_paused = {'state': False}
    def on_key(event):
        if event.key == 'p':
            zoom_paused['state'] = not zoom_paused['state']
            status = 'PAUSED' if zoom_paused['state'] else 'RUNNING'
            zoom_pause_text.set_text(f'Zoom: {status} (press p)')
            print(f"[INFO] Zoom view {status}")
    fig.canvas.mpl_connect('key_press_event', on_key)

    # Frame counter for throttling heavy updates
    frame_n = [0]
    bpm_buf = deque(maxlen=SAMPLE_RATE_HZ * 4)   # 4-second window for BPM

    def update(_):
        frame_n[0] += 1
        n_new = 0

        # Drain queue
        while not data_q.empty() and n_new < 60:
            try:
                ecg_raw, ecg_mv, ax_g, ay_g, az_g, leads_ok = data_q.get_nowait()
            except queue.Empty:
                break

            # Pre-filter
            mv_hp     = filt_hp.step(ecg_mv)
            mv_clean  = filt_notch.step(mv_hp)

            # Adaptive filter
            #ref       = np.array([ax_g, ay_g, az_g])
            #mv_lms    = adaptive.update(mv_clean, ref) if leads_ok else 0.0
            ref       = np.array([ax_g, ay_g, az_g])

            mv_scaled = mv_clean / 500.0
            ref_norm  = ref / (np.linalg.norm(ref) + 1e-6)
            mv_lms    = adaptive.update(mv_scaled, ref_norm) * 500.0 if leads_ok else 0.0

            buf_raw.append(mv_clean)
            buf_filt.append(mv_lms)
            buf_ax.append(ax_g)
            buf_ay.append(ay_g)
            buf_az.append(az_g)
            bpm_buf.append(mv_lms)

            # Leads-off indicator
            if not leads_ok:
                leads_text.set_text('⚠ LEADS OFF')
                leads_text.set_color('#f85149')
            else:
                leads_text.set_text('LEADS OK')
                leads_text.set_color('#3fb950')
            n_new += 1

        if n_new == 0:
            return (ln_raw, ln_filt, ln_ax, ln_ay, ln_az,
                    ln_psd_raw, ln_psd_filt,
                    ln_noise_zoom,
                    ln_zoom_raw, ln_zoom_filt, peaks_scatter, zoom_pause_text)

        # Update ECG traces
        raw_arr  = np.array(buf_raw)
        filt_arr = np.array(buf_filt)
        ln_raw.set_ydata(raw_arr)
        ln_filt.set_ydata(filt_arr)
        y_lo = min(raw_arr.min(), filt_arr.min()) - 50
        y_hi = max(raw_arr.max(), filt_arr.max()) + 50
        ax_ecg.set_ylim(y_lo, y_hi)

        # Zoomed noise ECG panel
        noise_arr = raw_arr - filt_arr
        noise_zoom = noise_arr[-zoom_len:]
        ln_noise_zoom.set_ydata(noise_zoom)
        ax_noise_zoom.set_ylim(noise_zoom.min() - 20, noise_zoom.max() + 20)

        # Zoomed ECG panel
        if not zoom_paused['state']:
            zoom_arr_raw  = raw_arr[-zoom_len:]
            zoom_arr_filt = filt_arr[-zoom_len:]
            ln_zoom_raw.set_ydata(zoom_arr_raw)
            ln_zoom_filt.set_ydata(zoom_arr_filt)
            ax_zoom.set_ylim(min(zoom_arr_raw.min(), zoom_arr_filt.min()) - 20,
                             max(zoom_arr_raw.max(), zoom_arr_filt.max()) + 20)
            ax_zoom.set_xlim(-ZOOM_SECONDS, 0)
            peak_threshold = zoom_arr_filt.mean() + 0.35 * (zoom_arr_filt.max() - zoom_arr_filt.min())
            peaks, _ = find_peaks(zoom_arr_filt, height=peak_threshold,
                                  distance=int(0.2 * SAMPLE_RATE_HZ))
            if len(peaks) > 0:
                peak_x = np.linspace(-ZOOM_SECONDS, 0, zoom_len)[peaks]
                peak_y = zoom_arr_filt[peaks]
                peaks_scatter.set_offsets(np.column_stack([peak_x, peak_y]))
            else:
                peaks_scatter.set_offsets(np.empty((0, 2)))

        # Accelerometer
        ln_ax.set_ydata(np.array(buf_ax))
        ln_ay.set_ydata(np.array(buf_ay))
        ln_az.set_ydata(np.array(buf_az))
        vals = np.concatenate([list(buf_ax), list(buf_ay), list(buf_az)])
        ax_accel.set_ylim(vals.min()-0.1, vals.max()+0.1)

        # PSD (every 25 frames)
        if frame_n[0] % 25 == 0:
            win   = np.hanning(BUFFER_SIZE)
            psd_r = np.abs(np.fft.rfft(raw_arr  * win)) ** 2 + 1e-12
            psd_f = np.abs(np.fft.rfft(filt_arr * win)) ** 2 + 1e-12
            freqs = np.fft.rfftfreq(BUFFER_SIZE, 1/SAMPLE_RATE_HZ)
            ln_psd_raw.set_data(freqs, psd_r)
            ln_psd_filt.set_data(freqs, psd_f)
            ax_psd.set_ylim(psd_f.min()*0.1, max(psd_r.max(), psd_f.max())*10)

        # Coefficients (every 20 frames)
        if frame_n[0] % 20 == 0:
            w = adaptive.w
            for bar, h in zip(bar_coef, w):
                bar.set_height(h)
                bar.set_color('#3fb950' if h >= 0 else '#f85149')
            if len(w) > 0:
                ax_coef.set_ylim(w.min()-0.01, w.max()+0.01)

        return (ln_raw, ln_filt, ln_ax, ln_ay, ln_az,
                ln_psd_raw, ln_psd_filt,
                ln_noise_zoom,
                ln_zoom_raw, ln_zoom_filt, peaks_scatter, zoom_pause_text)

    ani = animation.FuncAnimation(
        fig, update, interval=40, blit=False, cache_frame_data=False
    )

    print("[INFO] Plot window open. Close window to quit.")
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        if not args.demo:
            acq.stop()
        print(f"[INFO] Log saved to {args.log}")


if __name__ == '__main__':
    main()


