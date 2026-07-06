import numpy as np
from scipy.fftpack import dct
from scipy.signal import butter, filtfilt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# =====================================================
#                1. FILE READING
# =====================================================
def read_signal_file(filename):
    beats = []
    with open(filename, "r") as file:
        for line in file:
            line = line.strip()
            if line:
                parts = line.split('|')
                numbers = [float(p) for p in parts if p.strip() != ""]
                beats.append(numbers)
    return beats

normal_train = read_signal_file("Normal_Train.txt")
pvc_train    = read_signal_file("PVC_Train.txt")
normal_test  = read_signal_file("Normal_Test.txt")
pvc_test     = read_signal_file("PVC_Test.txt")

# =====================================================
#                2. BANDPASS FILTER
# =====================================================
b, a = butter(N=4, Wn=[0.5, 40], btype='band', fs=360)

def apply_bandpass(signal):
    return filtfilt(b, a, signal)

normal_train = [apply_bandpass(b) for b in normal_train]
pvc_train    = [apply_bandpass(b) for b in pvc_train]
normal_test  = [apply_bandpass(b) for b in normal_test]
pvc_test     = [apply_bandpass(b) for b in pvc_test]

# =====================================================
#       3. OUTLIER REMOVAL (Optional but recommended)
# =====================================================
def remove_outliers(beats, threshold=2):
    beats = np.array(beats)
    mean_beat = np.mean(beats, axis=0)
    dists = np.linalg.norm(beats - mean_beat, axis=1)
    mask = dists < np.mean(dists) + threshold * np.std(dists)
    return beats[mask].tolist()

normal_train = remove_outliers(normal_train)
pvc_train    = remove_outliers(pvc_train)
print("Norm After remove outliers", len(normal_train))
print("PVC After remove outliers", len(pvc_train))
# =====================================================
#                4. FEATURE EXTRACTION
# =====================================================
def extract_features(beat, n_ac=20, n_dct=20):

    # 1) Normalize beat
    beat = (beat - np.mean(beat)) / np.std(beat)

    # -------------------------------------------------------
    # 2) Autocorrelation
    # -------------------------------------------------------
    ac = np.correlate(beat, beat, mode="full")
    ac = ac[len(ac)//2:]  # positive lags
    ac_idx = np.argsort(np.abs(ac))[::-1]   # sort descending by |value|
    top_ac = ac[ac_idx[:n_ac]]


    dct_vals = dct(top_ac, norm='ortho')

    non_zero_dct = dct_vals[np.abs(dct_vals) > 1e-6]

    if len(non_zero_dct) > n_dct:
        idx2 = np.argsort(np.abs(non_zero_dct))[::-1]
        non_zero_dct = non_zero_dct[idx2[:n_dct]]

    # -------------------------------------------------------
    # 7) Final Feature Vector = top AC + filtered DCT
    # -------------------------------------------------------
    final_features = np.concatenate([top_ac, non_zero_dct])

    return final_features


# Build training dataset
X_train = []
y_train = []

for b in normal_train:
    X_train.append(extract_features(b))
    y_train.append(0)

for b in pvc_train:
    X_train.append(extract_features(b))
    y_train.append(1)

X_train = np.array(X_train)
y_train = np.array(y_train)

# Build testing dataset
X_test = []
y_test = []

for b in normal_test:
    X_test.append(extract_features(b))
    y_test.append(0)

for b in pvc_test:
    X_test.append(extract_features(b))
    y_test.append(1)

X_test = np.array(X_test)
y_test = np.array(y_test)

# =====================================================
#                5. NORMALIZATION
# =====================================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# =====================================================
#                6. TRAIN KNN
# =====================================================
k = 5
knn = KNeighborsClassifier(n_neighbors=k, weights="distance")
knn.fit(X_train, y_train)

# =====================================================
#                7. PREDICTION & METRICS
# =====================================================
y_pred = knn.predict(X_test)
TrianAcc = accuracy_score(y_train,knn.predict(X_train) )
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n==================== RESULTS ====================")
print(f"Training Accuracy: {TrianAcc*100:.2f}%")
print(f"Accuracy: {accuracy*100:.2f}%")
print("\nConfusion Matrix:")
print(cm)

TP = cm[1][1]
TN = cm[0][0]
FP = cm[0][1]
FN = cm[1][0]

sensitivity = TP / (TP + FN)
specificity = TN / (TN + FP)
precision   = TP / (TP + FP)

print(f"\nSensitivity (PVC Detect): {sensitivity*100:.2f}%")
print(f"Specificity (Normal Detect): {specificity*100:.2f}%")
print(f"Precision (PVC accuracy): {precision*100:.2f}%")

# =====================================================
#           8. VISUALIZE SOME SIGNALS
# =====================================================
plt.figure(figsize=(10,4))
plt.title("Sample Normal Train Beats")
for i in range(min(5, len(normal_train))):
    plt.plot(normal_train[i], alpha=0.7)
plt.show()

plt.figure(figsize=(10,4))
plt.title("Sample PVC Train Beats")
for i in range(min(5, len(pvc_train))):
    plt.plot(pvc_train[i], alpha=0.7)
plt.show()
