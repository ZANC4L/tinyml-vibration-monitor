# TinyML Vibration Monitoring on ESP32-S3

Fully offline condition-monitoring system: a 3-axis accelerometer feeds a hand-implemented neural network running directly on a microcontroller — no cloud, no ML framework, <10 ms inference.

**Normal → Warning → Critical, classified in real time, entirely on a €5 chip.**

![Test setup: ADXL345 accelerometer mounted on a USB fan, wired to a XIAO ESP32-S3 on a breadboard](docs/images/setup.jpeg)

*The actual test rig: ADXL345 mounted on a USB fan neck, wired to a Seeed Studio XIAO ESP32-S3 on a breadboard. Tape applied to the fan blades creates reproducible imbalance states (Normal / Warning / Critical).*

## Why this exists

Most "TinyML" tutorials stop at "run a pretrained model on a dev board." This project instead asks the engineering question: *what does it take to get a full sense → feature → classify → act pipeline running deterministically on resource-constrained hardware, using nothing but MicroPython?* The answer involved hand-implementing the neural network's forward pass with zero ML libraries — a deliberate constraint that guarantees fixed memory and runtime, which matters when you're deploying to hardware with kilobytes, not gigabytes, to spare.

## System overview

```
ADXL345 (I²C, 3-axis accel)
        ↓
ESP32-S3 (MicroPython)
        ↓
Feature Engine  →  mean, std, RMS  (per 120-sample window, ~0.24s @ ~500 Hz)
        ↓
MLP Classifier  →  3–4–3 architecture, tanh hidden layer, softmax output
        ↓
Normal / Warning / Critical  →  serial output + LED signaling
```

A parallel **heuristic cross-check** (ratio of current std-dev to a boot-time calibrated reference) runs alongside the ML classifier as a plausibility check — the LED display is driven only by the ML output, but the heuristic flags disagreement for debugging. This dual-track approach is a deliberate sanity-check pattern for production ML on embedded hardware, not a redundant afterthought.

## Hardware

| Component | Role |
|---|---|
| Seeed Studio XIAO ESP32-S3 | Dual-core MCU, MicroPython firmware, inference |
| ADXL345 | 3-axis accelerometer, I²C (SCL: GPIO 6, SDA: GPIO 5), full-resolution ±2g, 100 Hz |
| USB fan + tape | Test rig — tape on rotor blades creates reproducible, controllable imbalance |

## The model

- **Features:** mean (μ), standard deviation (σ), RMS — computed per 120-sample window. Deliberately simple: spectral/frequency features were ruled out early as unnecessary MCU overhead once std-dev and RMS alone showed clean, monotonic separation between classes (see `/data/feature_stats.md`).
- **Architecture:** MLP, 3 input → 4 hidden (tanh) → 3 output (softmax). Trained offline in Python on labeled CSV windows; only the resulting weights (`nn_params.json`) are shipped to the device.
- **Inference:** forward pass implemented manually in MicroPython — scalar arithmetic only, no library dependency, deterministic memory/runtime by construction.
- **Calibration:** on boot, 6 measurement windows establish a reference std-dev (`σ_ref`) used by the heuristic cross-check to normalize for mounting/hardware variation.

## Measured results

| Metric | Value |
|---|---|
| Inference latency | < 10 ms |
| Power draw | ~0.5–2 W |
| Sample window | 120 raw samples per feature vector (~2 ms/sample) |
| Windows per class (dataset in `/data`) | 149–152 |
| Connectivity | none required — fully offline |

Feature separation across classes, measured on the dataset in this repo:

| Feature | Normal (n=149) | Warning (n=152) | Critical (n=152) |
|---|---|---|---|
| mean | 67.48 ± 1.01 | 67.48 ± 1.28 | 69.92 ± 2.18 |
| std | 132.86 ± 1.21 | 142.85 ± 1.26 | 171.72 ± 1.73 |
| rms | 149.02 ± 1.11 | 157.99 ± 1.25 | 185.42 ± 1.91 |

`std` and `rms` separate cleanly and monotonically across all three states; `mean` barely shifts and contributes little on its own — kept in the feature vector for robustness rather than discriminative power.

**Implementation note:** `rms` here is derived as `sqrt(mean² + std²)` rather than an independent sample-wise root-mean-square — a deliberate simplification that still tracks vibration intensity well (see table above) while avoiding a second full pass over the raw samples.

## Engineering challenges (and how they were handled)

- **Sampling-rate instability under MicroPython:** high sampling rates caused instability/connection drops; the runtime's lack of hard real-time guarantees required trading off temporal resolution against system stability rather than chasing a fixed sample rate.
- **ADXL345 sensor noise:** raw-signal classification was ruled out in favor of windowed statistical features, which are inherently more robust to short-term noise than point measurements.
- **Mechanical reproducibility:** real mechanical systems are sensitive to small environmental changes — the test rig (tape on a fan rotor) was deliberately simplified to produce clearly separable, repeatable states rather than chasing unrealistic measurement precision.

## Repository structure

```
LICENSE               — MIT
README.md
/firmware
  main.py           — on-device inference: feature calc, forward pass, ML + heuristic cross-check, LED/serial output
  adxl345.py        — minimal hand-written I²C driver (measure mode, full-res ±2g, 100 Hz)
  nn_params.json    — exported trained weights (mean/std normalization + MLP parameters)
/logger
  feature_logger.py — standalone MicroPython script: records timed accelerometer windows to CSV
  adxl345.py        — same driver, used standalone during data collection
/training
  train_nn.py       — offline: loads CSVs, trains the 3–4–3 MLP (SGD + cross-entropy), exports nn_params.json
/data
  normal.csv, warning.csv, critical.csv   — labeled feature datasets (time_ms, mean, std, rms, label)
```

**How the pieces connect:** `feature_logger.py` runs on the ESP32-S3 to collect labeled data → CSVs are moved to a PC → `train_nn.py` trains the MLP and exports `nn_params.json` → that file is copied back onto the device and loaded by `main.py` at boot for on-device inference. Training happens once, offline; inference runs continuously, on-device, using nothing but the exported parameters. The `adxl345.py` I²C driver (measure mode, full-resolution ±2g, 100 Hz internal bandwidth, raw signed 16-bit reads) is hand-written rather than an off-the-shelf library, kept deliberately minimal for a resource-constrained MCU.

## Reproducing this

- Sensor: ADXL345 (3-axis) via I²C
- MCU: ESP32-S3 (Seeed Studio XIAO), MicroPython
- Window size: N = 120 samples (~0.24 s @ ~500 Hz)
- Classes: Normal / Warning / Critical, 151 labeled windows each
- Training: offline in Python, cross-entropy loss, gradient descent
- Inference: on-device, manual forward pass, no ML libraries

## Related work

This project's classifier and constraint reasoning feed directly into a broader decision framework for AI deployment architecture in robotics - see [edge-ai-decision-framework](https://github.com/ZANC4L/edge-ai-decision-framework), developed as part of a bachelor's thesis (grade 1.4) that extends this system alongside two further proof-of-concept implementations (real-time object detection on Hailo-8 NPU, offline LLM-based voice control).

## License

MIT — see [LICENSE](LICENSE).
