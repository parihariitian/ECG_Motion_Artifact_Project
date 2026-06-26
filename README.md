# ECG Motion Artifact Project

A complete end-to-end project for acquiring ECG signals, reducing motion artifacts, and generating analysis reports. The system combines an Arduino-based hardware setup with Python-based signal processing to clean noisy ECG data and visualize the improvement.

## Overview

This project is designed to record ECG signals from an AD8232 sensor while also capturing motion data from an MPU6050 accelerometer. The Python host then applies adaptive filtering techniques to reduce motion-induced noise and produce useful visual and PDF-based analysis outputs.

The main goal is to improve the quality of ECG signals in situations where motion artifacts are present, such as during movement or physical activity.

## What this project does

- Acquires ECG and accelerometer data from hardware
- Logs raw data to CSV for offline analysis
- Runs real-time filtering and visualization
- Supports offline batch analysis from saved CSV files
- Generates PDF reports with plots and signal metrics
- Includes a demo mode that works without hardware

## Project components

- Hardware firmware: [runner_out.ino](runner_out.ino)
- Real-time processing script: [ecg_realtime.py](ecg_realtime.py)
- Offline analysis script: [ecg_analyse.py](ecg_analyse.py)
- Sample log data: [ecg_log.csv](ecg_log.csv)
- Supporting documents and reports: [Report](Report), [Research_Papers](Research_Papers), [Images](Images)

## Hardware requirements

Recommended hardware:

- Arduino Uno or compatible board
- AD8232 ECG sensor module
- MPU6050 accelerometer module
- Jumper wires and breadboard
- USB cable for Arduino connection

The wiring is based on the circuit diagrams and notes available in [Images](Images).

## Software requirements

Python 3.8+ is recommended.

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Required packages include:

- numpy
- scipy
- matplotlib
- pyserial

## Project structure

```text
ECG_Motion_Artifact_Project/
├── ecg_analyse.py          # Offline ECG analysis and PDF report generation
├── ecg_realtime.py         # Real-time acquisition and visualization
├── ecg_log.csv             # Sample ECG log data
├── runner_out.ino          # Arduino firmware for data acquisition
├── requirements.txt        # Python dependencies
├── package.json            # Node metadata (not core to the signal pipeline)
├── Report/                 # Project report PDFs
├── Research_Papers/        # Related research papers
├── Images/                 # Circuit diagrams and visuals
└── README.md               # Project documentation
```

## Setup instructions

### 1. Upload the Arduino firmware

Open [runner_out.ino](runner_out.ino) in the Arduino IDE and upload it to your Arduino board.

Make sure the board is connected properly and the pins used by the sketch match your hardware wiring.

### 2. Install Python dependencies

From the project root, run:

```bash
pip install -r requirements.txt
```

### 3. Verify the serial port

If you are using Windows, the port may be something like `COM3` or `COM4`.

On Linux/macOS, it may look like `/dev/ttyUSB0` or `/dev/cu.usbmodem...`.

## Running the project

### Option A: Real-time ECG processing

Run the real-time script:

```bash
python ecg_realtime.py
```

You can also specify the port explicitly:

```bash
python ecg_realtime.py --port COM3
```

Optional arguments:

- `--algo lms` or `--algo rls`
- `--mu 0.01` for LMS tuning
- `--order 32` for filter order
- `--log ecg_log.csv` to change the output log file
- `--demo` for synthetic demo mode without hardware

### Option B: Offline batch analysis

If you already have a CSV log file such as [ecg_log.csv](ecg_log.csv), run:

```bash
python ecg_analyse.py --input ecg_log.csv --output ecg_report.pdf
```

This creates a PDF report containing:

- filtered vs raw ECG plots
- zoom-in views
- signal spectrum information
- LMS coefficient visualization
- signal statistics such as standard deviation

## Data format

The real-time script writes CSV rows with these columns:

- `timestamp_s`
- `ecg_raw`
- `ecg_mv`
- `accel_x`
- `accel_y`
- `accel_z`
- `leads_ok`

The offline analysis script expects the same structure and uses the columns `ecg_mv`, `accel_x`, `accel_y`, `accel_z`, and `leads_ok`.

## How the filtering works

The pipeline uses three stages:

1. High-pass filtering to remove baseline drift
2. Notch filtering to remove power-line noise
3. Adaptive filtering using accelerometer data as a reference signal to reduce motion artifacts

The real-time script supports both LMS and RLS adaptive filtering approaches.

## Notes and troubleshooting

- If the serial port is not detected automatically, provide it manually with `--port`.
- If the plot window does not appear, make sure Matplotlib is installed correctly.
- If the Arduino does not respond, verify the wiring and USB connection.
- If the ECG signal looks unstable, check the electrode placement and lead connection.
- In demo mode, the system runs synthetic signals and can be used to test the Python workflow without hardware.

## Output files

After running the scripts, you may generate or update:

- [ecg_log.csv](ecg_log.csv) for recorded data
- PDF reports such as [ecg_report.pdf](ecg_report.pdf) if generated
- plots displayed in the live interface during real-time processing

## References and supporting materials

The project also contains:

- academic report PDFs in [Report](Report)
- research papers in [Research_Papers](Research_Papers)
- circuit diagrams and visual documentation in [Images](Images)

## Summary

This project demonstrates a practical approach to ECG signal enhancement by combining biomedical sensors, embedded firmware, and adaptive signal processing. It is suitable for learning, experimentation, and academic demonstrations focused on motion artifact reduction in ECG signals.
