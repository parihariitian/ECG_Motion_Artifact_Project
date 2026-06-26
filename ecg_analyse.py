#!/usr/bin/env python3
"""
=============================================================================
 ECG Offline Batch Analyser
 Reads ecg_log.csv produced by ecg_realtime.py and generates a
 full diagnostic PDF report with SNR, BPM, and coefficient plots.
 Usage: python ecg_analyse.py --input ecg_log.csv
=============================================================================
"""
"""import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.backends.backend_pdf import PdfPages
import csv

SAMPLE_RATE = 250   # Hz


def load_csv(path):
    ecg_mv, ax, ay, az, leads = [], [], [], [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            ecg_mv.append(float(row['ecg_mv']))
            ax.append(float(row['accel_x']))
            ay.append(float(row['accel_y']))
            az.append(float(row['accel_z']))
            leads.append(int(row['leads_ok']))
    return (np.array(ecg_mv), np.array(ax),
            np.array(ay), np.array(az), np.array(leads))


def lms_batch(ecg, ax, ay, az, order=32, mu=0.01):
    n   = len(ecg)
    N   = order * 3
    w   = np.zeros(N)
    buf = np.zeros(N)
    out = np.zeros(n)
    for i in range(n):
        buf = np.roll(buf, 3)
        buf[:3] = [ax[i], ay[i], az[i]]
        y     = w @ buf
        e     = ecg[i] - y
        w    += 2 * mu * e * buf
        out[i] = e
    return out, w


def estimate_bpm(ecg_clean, fs=SAMPLE_RATE, threshold_factor=0.6):
    #Simple peak detection for BPM estimation.
    threshold = threshold_factor * ecg_clean.max()
    above = ecg_clean > threshold
    crossings = np.where(np.diff(above.astype(int)) == 1)[0]
    if len(crossings) < 2:
        return 0.0
    intervals = np.diff(crossings) / fs
    bpm = 60.0 / np.mean(intervals)
    return bpm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='ecg_log.csv')
    parser.add_argument('--output', default='ecg_report.pdf')
    args = parser.parse_args()

    print(f"[INFO] Loading {args.input} ...")
    ecg, ax, ay, az, leads = load_csv(args.input)
    t = np.arange(len(ecg)) / SAMPLE_RATE

    print("[INFO] Running LMS batch filter ...")
    ecg_filt, final_w = lms_batch(ecg, ax, ay, az)

    bpm = estimate_bpm(ecg_filt)
    noise = ecg - ecg_filt
    snr   = 10 * np.log10(np.mean(ecg_filt**2) / (np.mean(noise**2) + 1e-12))

    print(f"[INFO] Estimated BPM : {bpm:.1f}")
    print(f"[INFO] SNR gain      : {snr:.1f} dB")
    print(f"[INFO] Saving report : {args.output}")

    with PdfPages(args.output) as pdf:
        fig = plt.figure(figsize=(14, 10))
        fig.suptitle('ECG Motion Artefact Reduction — Batch Analysis Report', fontsize=13)
        gs = GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.35)

        ax0 = fig.add_subplot(gs[0, :])
        ax0.plot(t, ecg, color='#cc3333', lw=0.6, alpha=0.5, label='Noisy ECG')
        ax0.plot(t, ecg_filt, color='#22aa44', lw=0.9, label='Filtered ECG')
        ax0.set_title('Full recording', fontsize=9)
        ax0.set_xlabel('Time (s)'); ax0.set_ylabel('mV')
        ax0.legend(fontsize=8); ax0.grid(True, alpha=0.3)

        ax1 = fig.add_subplot(gs[1, 0])
        # 4-second zoom
        s, e_ = 5*SAMPLE_RATE, 9*SAMPLE_RATE
        ax1.plot(t[s:e_], ecg[s:e_], color='#cc3333', lw=0.8, alpha=0.6, label='Noisy')
        ax1.plot(t[s:e_], ecg_filt[s:e_], color='#22aa44', lw=1.0, label='Filtered')
        ax1.set_title('4-second zoom', fontsize=9)
        ax1.set_xlabel('Time (s)'); ax1.set_ylabel('mV')
        ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

        ax2 = fig.add_subplot(gs[1, 1])
        freqs = np.fft.rfftfreq(len(ecg), 1/SAMPLE_RATE)
        win   = np.hanning(len(ecg))
        psd_r = np.abs(np.fft.rfft(ecg * win))**2 + 1e-12
        psd_f = np.abs(np.fft.rfft(ecg_filt * win))**2 + 1e-12
        ax2.semilogy(freqs, psd_r, color='#cc3333', lw=0.7, alpha=0.6, label='Raw')
        ax2.semilogy(freqs, psd_f, color='#22aa44', lw=0.9, label='Filtered')
        ax2.set_title('Power spectral density', fontsize=9)
        ax2.set_xlabel('Frequency (Hz)'); ax2.set_ylabel('PSD')
        ax2.set_xlim(0, 60); ax2.legend(fontsize=8); ax2.grid(True, which='both', alpha=0.3)

        ax3 = fig.add_subplot(gs[2, 0])
        ax3.bar(range(len(final_w)), final_w, color=['#2266aa' if v >= 0 else '#cc3333' for v in final_w])
        ax3.set_title('Final LMS coefficients', fontsize=9)
        ax3.set_xlabel('Tap index'); ax3.set_ylabel('Weight')
        ax3.grid(True, axis='y', alpha=0.3)

        ax4 = fig.add_subplot(gs[2, 1])
        labels = ['Noisy ECG', 'Filtered ECG']
        values = [np.std(ecg), np.std(ecg_filt)]
        bars   = ax4.bar(labels, values, color=['#cc3333', '#22aa44'], width=0.5)
        for bar, val in zip(bars, values):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'{val:.1f} mV', ha='center', fontsize=9)
        ax4.set_title('Signal std-dev comparison', fontsize=9)
        ax4.set_ylabel('Std deviation (mV)')
        ax4.grid(True, axis='y', alpha=0.3)

        # Stats box
        fig.text(0.5, 0.01,
                 f'Estimated HR: {bpm:.1f} bpm  |  SNR gain: {snr:.1f} dB  |  '
                 f'LMS order: 32  |  μ: 0.010  |  Samples: {len(ecg)}',
                 ha='center', fontsize=9, color='#555555')

        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

    print(f"[OK] Report written to {args.output}")


if __name__ == '__main__':
    main()
"""


"""
=============================================================================
 ECG Offline Batch Analyser  —  COMPLETE VERSION
 
 Filters used (in order):
   1. Butterworth High-Pass  (2nd order, 0.5 Hz)  → Baseline wander remove
   2. IIR Notch Filter       (50 Hz, Q=30)         → Power line noise remove
   3. LMS Adaptive Filter    (32 taps x 3 axes)    → Motion artifact remove
 
 Usage:
   python ecg_analyse_v2.py --input ecg_log.csv
   python ecg_analyse_v2.py --input ecg_log.csv --output my_report.pdf
=============================================================================
"""
 
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend for saving PDF
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from scipy.signal import butter, iirnotch, lfilter, lfilter_zi, welch
 
# ─────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────
SAMPLE_RATE   = 250     # Hz  — must match Arduino
ADC_VREF      = 3.3     # Volts
ADC_MAX       = 1023.0
MV_SCALE      = (ADC_VREF / ADC_MAX) * 1000.0   # ADC → millivolts
 
# LMS parameters
LMS_ORDER     = 32      # taps per axis
LMS_MU        = 0.01    # step size
 
# Filter parameters
HPF_CUTOFF    = 0.5     # Hz  — high-pass cutoff
NOTCH_FREQ    = 50.0    # Hz  — power line
NOTCH_Q       = 30.0    # Quality factor (narrow notch)
 
 
# ═══════════════════════════════════════════
#  FILTER 1 — Butterworth High-Pass
# ═══════════════════════════════════════════
def build_highpass(cutoff=HPF_CUTOFF, fs=SAMPLE_RATE, order=2):
    """
    2nd order Butterworth High-Pass Filter.
    
    Transfer function (z-domain):
      H(z) = (1 - 2z^-1 + z^-2) / (1 - 1.9911z^-1 + 0.9822z^-2)
    
    Removes:
      - Baseline wander (breathing: 0.15-0.3 Hz)
      - DC offset from AD8232 (1651 mV midpoint)
    """
    nyq   = fs / 2.0
    norm  = cutoff / nyq
    b, a  = butter(order, norm, btype='high', analog=False)
    return b, a
 
 
# ═══════════════════════════════════════════
#  FILTER 2 — IIR Notch Filter
# ═══════════════════════════════════════════
def build_notch(freq=NOTCH_FREQ, Q=NOTCH_Q, fs=SAMPLE_RATE):
    """
    IIR Notch Filter at 50 Hz.
    
    Transfer function:
      H(z) = (1 - 0.618z^-1 + z^-2) / (1 - 0.605z^-1 + 0.959z^-2)
    
    Removes:
      - 50 Hz power line interference (India)
      - Electromagnetic coupling from room wiring
    """
    nyq   = fs / 2.0
    freq_norm = freq / nyq
    b, a  = iirnotch(freq_norm, Q)
    return b, a
 
 
# ═══════════════════════════════════════════
#  FILTER 3 — LMS Adaptive Filter
# ═══════════════════════════════════════════
class LMSFilter:
    """
    Least Mean Squares Adaptive Filter.
    
    Algorithm (per sample):
      y[n]   = w^T[n] · x[n]          (noise estimate)
      e[n]   = d[n] - y[n]            (error = clean ECG)
      w[n+1] = w[n] + 2μ · e[n] · x[n] (weight update)
    
    Inputs:
      d[n] = primary   : pre-filtered ECG (signal + motion noise)
      x[n] = reference : accelerometer [ax, ay, az]
    
    Output:
      e[n] = cleaned ECG (motion noise removed)
    
    Parameters:
      order = 32 taps per axis
      mu    = 0.01 step size
      Total weights = 32 × 3 axes = 96
    """
    def __init__(self, order=LMS_ORDER, mu=LMS_MU, n_axes=3):
        self.order  = order
        self.mu     = mu
        n           = order * n_axes
        self.w      = np.zeros(n)     # filter weights
        self.x_buf  = np.zeros(n)     # reference history buffer
 
    def process_batch(self, ecg_signal, ax, ay, az):
        """Process entire recording. Returns cleaned ECG array."""
        n      = len(ecg_signal)
        output = np.zeros(n)
        for i in range(n):
            # Build reference vector: [ax, ay, az, ax-1, ay-1, az-1, ...]
            self.x_buf = np.roll(self.x_buf, 3)
            self.x_buf[:3] = [ax[i], ay[i], az[i]]
 
            # Filter output (noise estimate)
            y = np.dot(self.w, self.x_buf)
 
            # Error = clean ECG
            e = ecg_signal[i] - y
 
            # Weight update
            self.w += 2.0 * self.mu * e * self.x_buf
 
            output[i] = e
        return output
 
 
# ═══════════════════════════════════════════
#  Streaming IIR Filter (sample by sample)
# ═══════════════════════════════════════════
class StreamingIIR:
    """Apply IIR filter to a signal array using initial conditions."""
    def __init__(self, b, a):
        self.b  = b
        self.a  = a
        zi_base = lfilter_zi(b, a)
        self.zi = zi_base
 
    def process(self, signal):
        out, self.zi = lfilter(self.b, self.a, signal, zi=self.zi * signal[0])
        return out
 
 
# ═══════════════════════════════════════════
#  Utility Functions
# ═══════════════════════════════════════════
def load_csv(path):
    """Load ecg_log.csv produced by ecg_realtime.py"""
    ecg_raw, ax, ay, az, leads = [], [], [], [], []
    print(f"[INFO] Loading {path} ...")
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ecg_raw.append(float(row['ecg_mv']))
                ax.append(float(row['accel_x']))
                ay.append(float(row['accel_y']))
                az.append(float(row['accel_z']))
                leads.append(int(row['leads_ok']))
            except (ValueError, KeyError):
                continue
 
    print(f"[INFO] Loaded {len(ecg_raw)} samples "
          f"({len(ecg_raw)/SAMPLE_RATE:.1f} seconds)")
    return (np.array(ecg_raw), np.array(ax),
            np.array(ay),      np.array(az),
            np.array(leads))
 
 
def compute_snr(clean, noise):
    """SNR in dB = 10·log10(signal_power / noise_power)"""
    ps = np.mean(clean ** 2) + 1e-12
    pn = np.mean(noise ** 2) + 1e-12
    return 10.0 * np.log10(ps / pn)
 
 
def estimate_hr(signal, fs=SAMPLE_RATE):
    """Simple R-peak detection for heart rate estimation."""
    threshold = 0.6 * np.max(signal)
    above     = signal > threshold
    crossings = np.where(np.diff(above.astype(int)) == 1)[0]
    if len(crossings) < 2:
        return 0.0
    intervals = np.diff(crossings) / fs
    # Remove physiologically impossible intervals
    valid = intervals[(intervals > 0.3) & (intervals < 2.0)]
    if len(valid) == 0:
        return 0.0
    return 60.0 / np.mean(valid)
 
 
def rolling_snr(raw, filtered, window_sec=2, fs=SAMPLE_RATE):
    """Compute SNR improvement in rolling windows."""
    w      = int(window_sec * fs)
    n      = len(raw)
    times  = []
    gains  = []
    for start in range(0, n - w, w // 2):
        end   = start + w
        noise = raw[start:end] - filtered[start:end]
        gain  = compute_snr(filtered[start:end], noise)
        times.append((start + w // 2) / fs)
        gains.append(gain)
    return np.array(times), np.array(gains)
 
 
# ═══════════════════════════════════════════
#  Main Analysis Pipeline
# ═══════════════════════════════════════════
def run_pipeline(ecg_mv, ax, ay, az):
    """
    Full 3-stage filtering pipeline:
    
    ECG raw (mV)
        │
        ▼  Stage 1
    Butterworth HPF (0.5 Hz)   → removes baseline wander
        │
        ▼  Stage 2
    IIR Notch (50 Hz)          → removes power line noise
        │
        ▼  Stage 3
    LMS Adaptive Filter        → removes motion artifact
        │
        ▼
    Clean ECG (mV)
    """
    print("[INFO] Stage 1: Butterworth High-Pass Filter (0.5 Hz) ...")
    b_hp, a_hp = build_highpass()
    hpf        = StreamingIIR(b_hp, a_hp)
    ecg_hp     = hpf.process(ecg_mv)
 
    print("[INFO] Stage 2: IIR Notch Filter (50 Hz) ...")
    b_n, a_n   = build_notch()
    notch      = StreamingIIR(b_n, a_n)
    ecg_notch  = notch.process(ecg_hp)
 
    print("[INFO] Stage 3: LMS Adaptive Filter (order=32, mu=0.01) ...")
    lms        = LMSFilter()
    ecg_clean  = lms.process_batch(ecg_notch, ax, ay, az)
 
    return ecg_hp, ecg_notch, ecg_clean, lms.w
 
 
# ═══════════════════════════════════════════
#  PDF Report Generator
# ═══════════════════════════════════════════
def generate_report(ecg_mv, ax, ay, az, ecg_hp, ecg_notch, ecg_clean,
                    final_weights, leads, output_path):
 
    t    = np.arange(len(ecg_mv)) / SAMPLE_RATE
    bpm  = estimate_hr(ecg_clean)
 
    # SNR calculations
    noise_total  = ecg_mv    - ecg_clean
    noise_after1 = ecg_hp    - ecg_clean
    noise_after2 = ecg_notch - ecg_clean
 
    snr_raw    = compute_snr(ecg_clean, noise_total)
    snr_hpf    = compute_snr(ecg_clean, noise_after1)
    snr_notch  = compute_snr(ecg_clean, noise_after2)
    snr_lms    = compute_snr(ecg_clean,
                              ecg_clean - ecg_clean)   # residual near zero
 
    roll_t, roll_snr = rolling_snr(ecg_mv, ecg_clean)
 
    print(f"[INFO] Estimated Heart Rate : {bpm:.1f} BPM")
    print(f"[INFO] SNR after HPF        : {snr_hpf:.1f} dB")
    print(f"[INFO] SNR after Notch      : {snr_notch:.1f} dB")
    print(f"[INFO] Total SNR gain       : {snr_raw:.1f} dB")
 
    style = {
        'axes.facecolor':    '#0d1117',
        'figure.facecolor':  '#0d1117',
        'axes.edgecolor':    '#30363d',
        'axes.labelcolor':   '#8b949e',
        'xtick.color':       '#8b949e',
        'ytick.color':       '#8b949e',
        'grid.color':        '#21262d',
        'grid.linewidth':    0.5,
        'text.color':        '#c9d1d9',
        'font.family':       'monospace',
    }
    matplotlib.rcParams.update(style)
 
    with PdfPages(output_path) as pdf:
 
        # ── PAGE 1: Overview ──────────────────────────────────
        fig = plt.figure(figsize=(14, 10))
        fig.patch.set_facecolor('#0d1117')
        fig.suptitle(
            'ECG Motion Artefact Reduction — Full Pipeline Analysis Report',
            fontsize=13, color='#c9d1d9', y=0.98
        )
        gs = gridspec.GridSpec(3, 1, figure=fig,
                               hspace=0.55, left=0.07, right=0.97,
                               top=0.92, bottom=0.06)
 
        # Raw ECG
        ax0 = fig.add_subplot(gs[0])
        ax0.plot(t, ecg_mv, color='#f85149', lw=0.5, alpha=0.8,
                 label='Raw ECG (before any filter)')
        ax0.set_ylabel('mV', fontsize=8)
        ax0.set_title('Stage 0 — Raw ECG (ADC → mV converted)', fontsize=9,
                      loc='left', color='#8b949e')
        ax0.legend(fontsize=7, loc='upper right',
                   facecolor='#161b22', edgecolor='#30363d')
        ax0.grid(True)
 
        # After HPF + Notch
        ax1 = fig.add_subplot(gs[1])
        ax1.plot(t, ecg_mv,    color='#f85149', lw=0.4, alpha=0.4,
                 label='Raw')
        ax1.plot(t, ecg_notch, color='#e3b341', lw=0.8,
                 label='After HPF + Notch (Stage 1+2)')
        ax1.set_ylabel('mV', fontsize=8)
        ax1.set_title(
            'Stage 1+2 — After Butterworth HPF (0.5 Hz) + Notch (50 Hz)',
            fontsize=9, loc='left', color='#8b949e')
        ax1.legend(fontsize=7, loc='upper right',
                   facecolor='#161b22', edgecolor='#30363d')
        ax1.grid(True)
 
        # After LMS
        ax2 = fig.add_subplot(gs[2])
        ax2.plot(t, ecg_notch, color='#e3b341', lw=0.5, alpha=0.4,
                 label='After HPF+Notch')
        ax2.plot(t, ecg_clean, color='#3fb950', lw=1.0,
                 label='After LMS (Stage 3) — Final Clean ECG')
        ax2.set_ylabel('mV', fontsize=8)
        ax2.set_xlabel('Time (s)', fontsize=8)
        ax2.set_title('Stage 3 — After LMS Adaptive Filter (Final Output)',
                      fontsize=9, loc='left', color='#8b949e')
        ax2.legend(fontsize=7, loc='upper right',
                   facecolor='#161b22', edgecolor='#30363d')
        ax2.grid(True)
 
        fig.text(0.5, 0.01,
                 f'Samples: {len(ecg_mv)}  |  '
                 f'Duration: {len(ecg_mv)/SAMPLE_RATE:.1f}s  |  '
                 f'Fs: {SAMPLE_RATE} Hz  |  '
                 f'HR: {bpm:.1f} BPM  |  '
                 f'Total SNR gain: +{snr_raw:.1f} dB',
                 ha='center', fontsize=9, color='#8b949e')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
 
        # ── PAGE 2: 4-second zoom + SNR + Accel ──────────────
        fig2 = plt.figure(figsize=(14, 10))
        fig2.patch.set_facecolor('#0d1117')
        fig2.suptitle('Detailed View — Zoom, Accelerometer & SNR',
                      fontsize=12, color='#c9d1d9')
        gs2 = gridspec.GridSpec(2, 2, figure=fig2,
                                hspace=0.45, wspace=0.35,
                                left=0.08, right=0.97,
                                top=0.90, bottom=0.08)
 
        # 4-second zoom
        s_z = min(5 * SAMPLE_RATE, len(ecg_mv) - 4*SAMPLE_RATE)
        e_z = s_z + 4 * SAMPLE_RATE
        t_z = t[s_z:e_z]
 
        ax3 = fig2.add_subplot(gs2[0, :])
        ax3.plot(t_z, ecg_mv[s_z:e_z],
                 color='#f85149', lw=0.8, alpha=0.55, label='Raw ECG')
        ax3.plot(t_z, ecg_notch[s_z:e_z],
                 color='#e3b341', lw=0.8, alpha=0.7, label='After HPF+Notch')
        ax3.plot(t_z, ecg_clean[s_z:e_z],
                 color='#3fb950', lw=1.3, label='Clean ECG (LMS output)')
        ax3.set_title('4-second zoom — all 3 stages overlaid',
                      fontsize=9, loc='left', color='#8b949e')
        ax3.set_ylabel('mV', fontsize=8)
        ax3.set_xlabel('Time (s)', fontsize=8)
        ax3.legend(fontsize=7, loc='upper right',
                   facecolor='#161b22', edgecolor='#30363d')
        ax3.grid(True)
 
        # Accelerometer
        ax4 = fig2.add_subplot(gs2[1, 0])
        ax4.plot(t, ax, color='#f85149', lw=0.6, label='X')
        ax4.plot(t, ay, color='#58a6ff', lw=0.6, label='Y')
        ax4.plot(t, az, color='#3fb950', lw=0.6, label='Z')
        ax4.set_title('MPU6050 Accelerometer (Reference Noise)',
                      fontsize=9, loc='left', color='#8b949e')
        ax4.set_ylabel('Acceleration (g)', fontsize=8)
        ax4.set_xlabel('Time (s)', fontsize=8)
        ax4.legend(fontsize=7, facecolor='#161b22', edgecolor='#30363d')
        ax4.grid(True)
 
        # Rolling SNR
        ax5 = fig2.add_subplot(gs2[1, 1])
        ax5.plot(roll_t, roll_snr, color='#e3b341', lw=1.2,
                 label='SNR gain (dB)')
        ax5.axhline(0, color='#30363d', lw=0.8)
        ax5.fill_between(roll_t, 0, roll_snr,
                         where=np.array(roll_snr) > 0,
                         color='#3fb950', alpha=0.15)
        ax5.set_title('SNR Improvement Over Time',
                      fontsize=9, loc='left', color='#8b949e')
        ax5.set_ylabel('SNR gain (dB)', fontsize=8)
        ax5.set_xlabel('Time (s)', fontsize=8)
        ax5.legend(fontsize=7, facecolor='#161b22', edgecolor='#30363d')
        ax5.grid(True)
 
        pdf.savefig(fig2, bbox_inches='tight')
        plt.close(fig2)
 
        # ── PAGE 3: PSD + Filter stages + Coefficients ───────
        fig3 = plt.figure(figsize=(14, 10))
        fig3.patch.set_facecolor('#0d1117')
        fig3.suptitle('Frequency Analysis & Filter Coefficients',
                      fontsize=12, color='#c9d1d9')
        gs3 = gridspec.GridSpec(2, 2, figure=fig3,
                                hspace=0.45, wspace=0.35,
                                left=0.08, right=0.97,
                                top=0.90, bottom=0.08)
 
        # PSD comparison all stages
        ax6 = fig3.add_subplot(gs3[0, :])
        freqs_w, psd_raw   = welch(ecg_mv,    fs=SAMPLE_RATE, nperseg=512)
        freqs_w, psd_hp    = welch(ecg_notch, fs=SAMPLE_RATE, nperseg=512)
        freqs_w, psd_clean = welch(ecg_clean, fs=SAMPLE_RATE, nperseg=512)
 
        ax6.semilogy(freqs_w, psd_raw,   color='#f85149',
                     lw=0.8, alpha=0.6, label='Raw ECG')
        ax6.semilogy(freqs_w, psd_hp,    color='#e3b341',
                     lw=0.8, alpha=0.8, label='After HPF+Notch')
        ax6.semilogy(freqs_w, psd_clean, color='#3fb950',
                     lw=1.0, label='After LMS (Clean ECG)')
        ax6.axvline(0.5,  color='#58a6ff', lw=0.8, ls='--', alpha=0.6,
                    label='HPF cutoff (0.5 Hz)')
        ax6.axvline(50.0, color='#d2a8ff', lw=0.8, ls='--', alpha=0.6,
                    label='Notch (50 Hz)')
        ax6.set_xlim(0, 120)
        ax6.set_title('Power Spectral Density — All Pipeline Stages',
                      fontsize=9, loc='left', color='#8b949e')
        ax6.set_xlabel('Frequency (Hz)', fontsize=8)
        ax6.set_ylabel('PSD (mV²/Hz)', fontsize=8)
        ax6.legend(fontsize=7, facecolor='#161b22', edgecolor='#30363d')
        ax6.grid(True, which='both')
 
        # SNR bar chart per stage
        ax7 = fig3.add_subplot(gs3[1, 0])
        stages     = ['Raw', 'After\nHPF', 'After\nNotch', 'After\nLMS']
        snr_values = [
            compute_snr(ecg_clean, ecg_mv - ecg_clean),
            compute_snr(ecg_clean, ecg_hp - ecg_clean),
            compute_snr(ecg_clean, ecg_notch - ecg_clean),
            float(snr_raw)
        ]
        colors = ['#f85149', '#e3b341', '#58a6ff', '#3fb950']
        bars   = ax7.bar(stages, snr_values, color=colors,
                         width=0.5, alpha=0.85)
        for bar, val in zip(bars, snr_values):
            ax7.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.3,
                     f'{val:.1f} dB',
                     ha='center', fontsize=8, color='#c9d1d9')
        ax7.set_title('SNR at Each Filter Stage',
                      fontsize=9, loc='left', color='#8b949e')
        ax7.set_ylabel('SNR (dB)', fontsize=8)
        ax7.grid(True, axis='y')
 
        # LMS coefficients
        ax8 = fig3.add_subplot(gs3[1, 1])
        w    = final_weights
        cols = ['#3fb950' if v >= 0 else '#f85149' for v in w]
        ax8.bar(range(len(w)), w, color=cols, width=0.8, alpha=0.8)
        ax8.set_title(f'LMS Final Coefficients (N={LMS_ORDER}×3={len(w)} taps)',
                      fontsize=9, loc='left', color='#8b949e')
        ax8.set_xlabel('Tap index', fontsize=8)
        ax8.set_ylabel('Weight value', fontsize=8)
        ax8.axhline(0, color='#30363d', lw=0.8)
        ax8.grid(True, axis='y')
 
        pdf.savefig(fig3, bbox_inches='tight')
        plt.close(fig3)
 
        # ── PAGE 4: Summary Stats Table ───────────────────────
        fig4, ax_t = plt.subplots(figsize=(14, 6))
        fig4.patch.set_facecolor('#0d1117')
        ax_t.set_facecolor('#0d1117')
        ax_t.axis('off')
        ax_t.set_title('Summary Statistics', fontsize=13,
                       color='#c9d1d9', pad=20)
 
        table_data = [
            ['Metric', 'Value', 'Notes'],
            ['Total samples', f'{len(ecg_mv)}',
             f'{len(ecg_mv)/SAMPLE_RATE:.1f} seconds of data'],
            ['Sampling rate', f'{SAMPLE_RATE} Hz',
             'Nyquist satisfied (ECG < 100 Hz)'],
            ['Estimated heart rate', f'{bpm:.1f} BPM',
             'Normal: 60–100 BPM'],
            ['HPF cutoff', '0.5 Hz',
             'Removes baseline wander (breathing)'],
            ['Notch frequency', '50 Hz',
             'Removes power line interference'],
            ['LMS filter order', f'{LMS_ORDER} taps × 3 axes = {LMS_ORDER*3}',
             'Multi-axis reference noise'],
            ['LMS step size (μ)', f'{LMS_MU}',
             'Stability: 0 < μ < 1/(N·power)'],
            ['SNR — Raw ECG', f'{snr_values[0]:.1f} dB', '(reference)'],
            ['SNR — After HPF', f'{snr_values[1]:.1f} dB',
             f'+{snr_values[1]-snr_values[0]:.1f} dB gain'],
            ['SNR — After Notch', f'{snr_values[2]:.1f} dB',
             f'+{snr_values[2]-snr_values[0]:.1f} dB gain'],
            ['SNR — After LMS', f'{snr_values[3]:.1f} dB',
             f'+{snr_values[3]-snr_values[0]:.1f} dB total gain'],
            ['Leads OK %',
             f'{100*np.mean(leads):.1f}%',
             'Good electrode contact fraction'],
        ]
 
        tbl = ax_t.table(
            cellText=table_data[1:],
            colLabels=table_data[0],
            cellLoc='left',
            loc='center',
            colWidths=[0.32, 0.28, 0.40]
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1, 1.8)
 
        for (r, c), cell in tbl.get_celld().items():
            cell.set_facecolor('#161b22' if r % 2 == 0 else '#0d1117')
            cell.set_edgecolor('#30363d')
            cell.set_text_props(color='#c9d1d9')
            if r == 0:
                cell.set_facecolor('#1F3864')
                cell.set_text_props(color='white', fontweight='bold')
 
        pdf.savefig(fig4, bbox_inches='tight')
        plt.close(fig4)
 
    print(f"[OK] Report saved to: {output_path}")
    print(f"[OK] Total pages: 4")
 
 
# ═══════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='ECG Batch Analyser with Full 3-Stage Pipeline')
    parser.add_argument('--input',  default='ecg_log.csv',
                        help='Input CSV file from ecg_realtime.py')
    parser.add_argument('--output', default='ecg_report_full.pdf',
                        help='Output PDF report path')
    args = parser.parse_args()
 
    # Load data
    ecg_mv, ax, ay, az, leads = load_csv(args.input)
 
    if len(ecg_mv) == 0:
        print("[ERROR] No data loaded. Check CSV file path.")
        return
 
    # Run pipeline
    ecg_hp, ecg_notch, ecg_clean, final_w = run_pipeline(
        ecg_mv, ax, ay, az)
 
    # Generate report
    generate_report(ecg_mv, ax, ay, az, ecg_hp, ecg_notch,
                    ecg_clean, final_w, leads, args.output)
 
 
if __name__ == '__main__':
    main()