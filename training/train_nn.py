import csv
import json
import math
import random

# -------------------------------------------------
# Load feature CSV: time_ms, mean, std, rms, label
# -------------------------------------------------
def load_features(path):
    X, y = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                X.append([
                    float(row["mean"]),
                    float(row["std"]),
                    float(row["rms"])
                ])
                y.append(int(row["label"]))
            except:
                pass
    return X, y

# -------------------------------------------------
# Build dataset
# -------------------------------------------------
X, y = [], []

for path in ["NEWnormal.csv", "NEWwarning.csv", "NEWcritical.csv"]:
    Xi, yi = load_features(path)
    X.extend(Xi)
    y.extend(yi)

print("Samples per class:", {c: y.count(c) for c in set(y)})

if len(X) == 0:
    raise RuntimeError("Dataset is empty – check CSV format")

# -------------------------------------------------
# Feature normalization
# -------------------------------------------------
mean_vec = [sum(x[i] for x in X)/len(X) for i in range(3)]
std_vec  = []

for i in range(3):
    v = sum((x[i]-mean_vec[i])**2 for x in X)/len(X)
    std_vec.append(math.sqrt(v) or 1.0)

Xn = [[(x[i]-mean_vec[i])/std_vec[i] for i in range(3)] for x in X]

# -------------------------------------------------
# Tiny MLP: 3 → 4 → 3
# -------------------------------------------------
def rand():
    return random.uniform(-0.3, 0.3)

W1 = [[rand() for _ in range(4)] for _ in range(3)]
b1 = [0.0]*4
W2 = [[rand() for _ in range(3)] for _ in range(4)]
b2 = [0.0]*3

def tanh(x):
    return math.tanh(x)

def softmax(z):
    m = max(z)
    e = [math.exp(v-m) for v in z]
    s = sum(e)
    return [v/s for v in e]

# -------------------------------------------------
# Training (SGD + cross-entropy)
# -------------------------------------------------
EPOCHS = 1500
LR = 0.01

for epoch in range(EPOCHS):
    idxs = list(range(len(Xn)))
    random.shuffle(idxs)

    for i in idxs:
        x = Xn[i]
        t = y[i]

        # forward
        h = [tanh(sum(x[k]*W1[k][j] for k in range(3)) + b1[j]) for j in range(4)]
        z = [sum(h[j]*W2[j][k] for j in range(4)) + b2[k] for k in range(3)]
        p = softmax(z)

        # backward
        dz = [p[k] - (1 if k == t else 0) for k in range(3)]

        for j in range(4):
            for k in range(3):
                W2[j][k] -= LR * dz[k] * h[j]
        for k in range(3):
            b2[k] -= LR * dz[k]

        dh = [(1-h[j]**2) * sum(W2[j][k]*dz[k] for k in range(3)) for j in range(4)]
        for j in range(4):
            for k in range(3):
                W1[k][j] -= LR * dh[j] * x[k]
            b1[j] -= LR * dh[j]

    if (epoch+1) % 300 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS}")

# -------------------------------------------------
# Export for ESP
# -------------------------------------------------
params = {
    "mean_vec": mean_vec,
    "std_vec": std_vec,
    "W1": W1,
    "b1": b1,
    "W2": W2,
    "b2": b2
}

with open("nn_paramsNEW.json", "w") as f:
    json.dump(params, f, indent=2)

print("Saved nn_paramsNEW.json")

