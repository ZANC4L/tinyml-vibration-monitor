import time, json, math
from machine import Pin
from adxl345 import ADXL345

REPORT_MODE = True

# --------------------------------------------------
# LED SETUP (active-low)
# --------------------------------------------------
led = Pin(21, Pin.OUT)
led.value(1)

def led_normal():
    led.value(1)

def led_warning():
    led.value(0); time.sleep(0.20)
    led.value(1); time.sleep(0.20)

def led_critical():
    led.value(0); time.sleep(0.05)
    led.value(1); time.sleep(0.05)

# --------------------------------------------------
# Load NN parameters
# --------------------------------------------------
with open("nn_params.json") as f:
    nn = json.load(f)

mean_vec = nn["mean_vec"]
std_vec  = nn["std_vec"]
W1 = nn["W1"]   # 3x4
b1 = nn["b1"]   # 4
W2 = nn["W2"]   # 4x3
b2 = nn["b2"]   # 3

# --------------------------------------------------
# Math utilities
# --------------------------------------------------
def tanh(x): return math.tanh(x)

def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]

def argmax(v):
    return max(range(len(v)), key=lambda i: v[i])

# --------------------------------------------------
# TinyML forward pass
# --------------------------------------------------
def mlp_predict(features):
    # normalize
    x = [(features[i] - mean_vec[i]) / std_vec[i] for i in range(3)]

    # hidden layer
    h = []
    for j in range(4):
        s = sum(x[i] * W1[i][j] for i in range(3)) + b1[j]
        h.append(tanh(s))

    # output layer
    z = []
    for k in range(3):
        s = sum(h[j] * W2[j][k] for j in range(4)) + b2[k]
        z.append(s)

    probs = softmax(z)
    cls = argmax(probs)
    return probs, cls

# --------------------------------------------------
# ADXL345 init
# --------------------------------------------------
acc = ADXL345()
print("Hybrid TinyML Monitor — ML + std_ratio\n")

# --------------------------------------------------
# Feature computation
# --------------------------------------------------
def compute_features(samples=120):
    xs, ys, zs = [], [], []
    for _ in range(samples):
        x, y, z = acc.read_raw()
        xs.append(x); ys.append(y); zs.append(z)
        time.sleep(0.002)

    mean = (sum(xs) + sum(ys) + sum(zs)) / (3 * samples)
    var = (
        sum((v - mean)**2 for v in xs) +
        sum((v - mean)**2 for v in ys) +
        sum((v - mean)**2 for v in zs)
    ) / (3 * samples)
    std = math.sqrt(var)
    rms = math.sqrt(mean*mean + std*std)

    return mean, std, rms

# --------------------------------------------------
# Baseline calibration
# --------------------------------------------------
print("Calibrating baseline (no tape)\n")
BASE_STD = sum(compute_features()[1] for _ in range(6)) / 6
print("BASE_STD =", round(BASE_STD, 2), "\n")

# --------------------------------------------------
# Thresholds (fixed)
# --------------------------------------------------
THRESH_NORMAL  = 1.15
THRESH_WARNING = 1.35

# --------------------------------------------------
# Main loop
# --------------------------------------------------
print("=== Monitoring started ===\n")

while True:
    mean, std, rms = compute_features()
    std_ratio = std / BASE_STD
    probs, cls = mlp_predict((mean, std, rms))

    # std-based decision
    if std_ratio < THRESH_NORMAL:
        status_std = "NORMAL"
    elif std_ratio < THRESH_WARNING:
        status_std = "⚠️ WARNING"
    else:
        status_std = "🚨 CRITICAL"

    # ML-based decision
    status_ml = ["NORMAL", "⚠️ WARNING", "🚨 CRITICAL"][cls]

    # LED follows ML (can be discussed later)
    if cls == 0:
        led_normal()
    elif cls == 1:
        led_warning()
    else:
        led_critical()

    if REPORT_MODE:
        print(
            f"ML={status_ml:<8} probs={['%.2f'%p for p in probs]} | "
            f"STD={status_std:<8} std_ratio={std_ratio:.2f} | "
            f"mean={mean:.1f} std={std:.1f} rms={rms:.1f}"
        )
    else:
        print(f"ML={status_ml} | STD={status_std}")

    time.sleep(0.3)
