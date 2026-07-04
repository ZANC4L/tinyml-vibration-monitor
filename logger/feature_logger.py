import time
from adxl345 import ADXL345

# =================================================
# USER SETTINGS (CHANGE THESE)
# =================================================
FILENAME = "NEWcritical.csv"  # "warning.csv", "critical.csv"
LABEL    = 2                # 0=normal, 1=warning, 2=critical

RECORD_TIME_SEC = 60
WINDOW_SIZE     = 120
SAMPLE_DELAY    = 0.002     # 2 ms → ~500 Hz raw sampling

# =================================================
# Init sensor
# =================================================
acc = ADXL345()

# =================================================
# Prepare CSV file
# =================================================
with open(FILENAME, "w") as f:
    f.write("time_ms,mean,std,rms,label\n")

print(f"Recording {RECORD_TIME_SEC}s → {FILENAME} (label={LABEL})")

# =================================================
# Feature computation (IDENTICAL to mainML.py)
# =================================================
def compute_features():
    xs, ys, zs = [], [], []

    for _ in range(WINDOW_SIZE):
        x, y, z = acc.read_raw()
        xs.append(x)
        ys.append(y)
        zs.append(z)
        time.sleep(SAMPLE_DELAY)

    mean = (sum(xs)/WINDOW_SIZE +
            sum(ys)/WINDOW_SIZE +
            sum(zs)/WINDOW_SIZE) / 3

    var = (
        sum((v-mean)**2 for v in xs) +
        sum((v-mean)**2 for v in ys) +
        sum((v-mean)**2 for v in zs)
    ) / (3 * WINDOW_SIZE)

    std = var ** 0.5
    rms = (mean*mean + std*std) ** 0.5

    return mean, std, rms

# =================================================
# Timed logging loop
# =================================================
start_time = time.ticks_ms()
end_time   = start_time + RECORD_TIME_SEC * 1000

samples = 0

while time.ticks_ms() < end_time:
    m, s, r = compute_features()
    t = time.ticks_ms()

    with open(FILENAME, "a") as f:
        f.write(f"{t},{m:.3f},{s:.3f},{r:.3f},{LABEL}\n")

    samples += 1

print(f"Done. Saved {samples} feature windows to {FILENAME}")
