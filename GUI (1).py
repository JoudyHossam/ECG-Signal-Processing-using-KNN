import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from scipy.fftpack import dct
from scipy.signal import butter, filtfilt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# =====================================================
#                SIGNAL PROCESSING FUNCTIONS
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

# Bandpass filter
b, a = butter(N=4, Wn=[0.5, 40], btype='band', fs=360)

def apply_bandpass(signal):
    return filtfilt(b, a, signal)

def remove_outliers(beats, threshold=2):
    beats = np.array(beats)
    mean_beat = np.mean(beats, axis=0)
    dists = np.linalg.norm(beats - mean_beat, axis=1)
    mask = dists < np.mean(dists) + threshold * np.std(dists)
    return beats[mask].tolist()

def extract_features(beat, n_ac=10, n_dct=10):
    beat = (beat - np.mean(beat)) / np.std(beat)
    ac = np.correlate(beat, beat, mode="full")
    ac = ac[len(ac)//2:]
    ac_idx = np.argsort(np.abs(ac))[::-1]
    top_ac = ac[ac_idx[:n_ac]]
    dct_vals = dct(top_ac, norm='ortho')
    non_zero_dct = dct_vals[np.abs(dct_vals) > 1e-6]
    if len(non_zero_dct) > n_dct:
        idx2 = np.argsort(np.abs(non_zero_dct))[::-1]
        non_zero_dct = non_zero_dct[idx2[:n_dct]]
    return np.concatenate([top_ac, non_zero_dct])

# =====================================================
#                GUI APPLICATION (Delicate style)
# =====================================================
class ECG_GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("ECG PVC Detection - KNN Model")
        # subtle size and non-resizable for a clean look
        self.root.geometry("980x650")
        self.root.resizable(False, False)

        # gentle pastel palette
        self.bg = "#F7FAFC"       # very light
        self.panel = "#FFFFFF"    # white panels
        self.accent = "#7CA6C9"   # soft blue
        self.muted = "#6B7280"    # muted gray

        self.root.configure(bg=self.bg)

        # ttk style
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('TFrame', background=self.bg)
        style.configure('Card.TFrame', background=self.panel, relief='flat')
        style.configure('TLabel', background=self.bg, foreground=self.muted)
        style.configure('Header.TLabel', font=('Segoe UI', 18, 'bold'), background=self.bg, foreground=self.accent)
        style.configure('TButton', font=('Segoe UI', 10), padding=6)
        style.map('Accent.TButton', background=[('active', self.accent)], foreground=[('active', 'white')])

        # data paths
        self.train_normal_path = None
        self.train_pvc_path = None
        self.test_normal_path = None
        self.test_pvc_path = None

        # placeholders for loaded beats
        self.normal_train = []
        self.pvc_train = []

        self.build_gui()

    def build_gui(self):
        # Header
        header = ttk.Frame(self.root, style='TFrame')
        header.place(x=20, y=12, width=940, height=60)
        ttk.Label(header, text="ECG PVC Detection System", style='Header.TLabel').pack(anchor='w', padx=12)
        ttk.Label(header, text="KNN classifier · Autocorrelation + DCT features", font=('Segoe UI', 9), foreground=self.muted, background=self.bg).pack(anchor='w', padx=12)

        # Left control card
        control_card = ttk.Frame(self.root, style='Card.TFrame')
        control_card.place(x=20, y=90, width=420, height=520)

        ttk.Label(control_card, text="Data files", font=('Segoe UI', 12, 'bold'), background=self.panel).place(x=16, y=12)

        # File buttons
        btn_y = 50
        ttk.Button(control_card, text="Load Normal Train", command=lambda: self.load_file('normal_train')).place(x=16, y=btn_y, width=180)
        ttk.Button(control_card, text="Load PVC Train", command=lambda: self.load_file('pvc_train')).place(x=214, y=btn_y, width=180)

        ttk.Button(control_card, text="Load Normal Test", command=lambda: self.load_file('normal_test')).place(x=16, y=btn_y+46, width=180)
        ttk.Button(control_card, text="Load PVC Test", command=lambda: self.load_file('pvc_test')).place(x=214, y=btn_y+46, width=180)

        # Model controls
        ttk.Label(control_card, text="Model", font=('Segoe UI', 12, 'bold'), background=self.panel).place(x=16, y=150)
        ttk.Label(control_card, text="K (neighbors):", background=self.panel).place(x=16, y=185)
        self.k_spin = tk.Spinbox(control_card, from_=1, to=20, width=5, bd=0, font=('Segoe UI', 10))
        self.k_spin.place(x=120, y=183)

        self.scale_var = tk.DoubleVar(value=1.0)
       # ttk.Label(control_card, text="Outlier threshold:", background=self.panel).place(x=16, y=220)
        #self.outlier_entry = ttk.Entry(control_card)
       # self.outlier_entry.insert(0, '2')
      #  self.outlier_entry.place(x=140, y=220, width=60)

        ttk.Button(control_card, text="Train + Test Model", command=self.run_model, style='Accent.TButton').place(x=16, y=260, width=380, height=36)

        # Results box
        ttk.Label(control_card, text="Results", font=('Segoe UI', 12, 'bold'), background=self.panel).place(x=16, y=320)
        self.result_box = tk.Text(control_card, width=44, height=8, bd=0, bg=self.panel, fg=self.muted)
        self.result_box.place(x=16, y=350)

        # Right visualization card
        viz_card = ttk.Frame(self.root, style='Card.TFrame')
        viz_card.place(x=460, y=90, width=500, height=520)

        ttk.Label(viz_card, text="Visualizations", font=('Segoe UI', 12, 'bold'), background=self.panel).place(x=12, y=12)

        # Matplotlib figure (canvas)
        self.fig = Figure(figsize=(6,4), dpi=100)
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212)
        self.fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=viz_card)
        self.widget = self.canvas.get_tk_widget()
        self.widget.place(x=12, y=44, width=476, height=460)

        # small footer note
        ttk.Label(self.root, text="Tip: Use gentle pastel colours for presentation. Click 'Plot Sample Signals' after training.", font=('Segoe UI', 9), foreground=self.muted, background=self.bg).place(x=20, y=620)

    def load_file(self, file_type):
        path = filedialog.askopenfilename(filetypes=[('Text Files', '*.txt'), ('All Files','*.*')])
        if not path:
            return
        if file_type == 'normal_train': self.train_normal_path = path
        if file_type == 'pvc_train': self.train_pvc_path = path
        if file_type == 'normal_test': self.test_normal_path = path
        if file_type == 'pvc_test': self.test_pvc_path = path
        messagebox.showinfo('Loaded', f'Loaded file:\n{path}')

    def run_model(self):
        try:
            # basic checks
            if not all([self.train_normal_path, self.train_pvc_path, self.test_normal_path, self.test_pvc_path]):
                messagebox.showwarning('Missing files', 'Please load all four files (train/test for normal & pvc).')
                return

            normal_train = read_signal_file(self.train_normal_path)
            pvc_train = read_signal_file(self.train_pvc_path)
            normal_test = read_signal_file(self.test_normal_path)
            pvc_test = read_signal_file(self.test_pvc_path)

            normal_train = [apply_bandpass(b) for b in normal_train]
            pvc_train = [apply_bandpass(b) for b in pvc_train]
            normal_test = [apply_bandpass(b) for b in normal_test]
            pvc_test = [apply_bandpass(b) for b in pvc_test]

            try:
                thr = float(self.outlier_entry.get())
            except:
                thr = 2.0

            normal_train = remove_outliers(normal_train, threshold=thr)
            pvc_train = remove_outliers(pvc_train, threshold=thr)

            X_train, y_train = [], []
            for b in normal_train: X_train.append(extract_features(b)); y_train.append(0)
            for b in pvc_train:    X_train.append(extract_features(b)); y_train.append(1)

            X_test, y_test = [], []
            for b in normal_test: X_test.append(extract_features(b)); y_test.append(0)
            for b in pvc_test:    X_test.append(extract_features(b)); y_test.append(1)

            X_train, y_train = np.array(X_train), np.array(y_train)
            X_test, y_test = np.array(X_test), np.array(y_test)

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            k = int(self.k_spin.get()) if self.k_spin.get() else 5
            knn = KNeighborsClassifier(n_neighbors=k, weights='distance')
            knn.fit(X_train, y_train)

            y_pred = knn.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)
            train_acc = accuracy_score(y_train, knn.predict(X_train))

            # metrics
            TP = cm[1][1] if cm.shape == (2,2) else 0
            TN = cm[0][0] if cm.shape == (2,2) else 0
            FP = cm[0][1] if cm.shape == (2,2) else 0
            FN = cm[1][0] if cm.shape == (2,2) else 0

            sens = TP / (TP + FN) if (TP + FN) > 0 else 0
            spec = TN / (TN + FP) if (TN + FP) > 0 else 0
            prec = TP / (TP + FP) if (TP + FP) > 0 else 0

            # show results
            self.result_box.delete('1.0', tk.END)
            self.result_box.insert(tk.END, f'Accuracy: {acc*100:.2f}%\n')
            self.result_box.insert(tk.END, f'Train Accuracy: {train_acc*100:.2f}%\n')
            self.result_box.insert(tk.END, f'Sensitivity: {sens*100:.2f}%\n')
            self.result_box.insert(tk.END, f'Specificity: {spec*100:.2f}%\n')
            self.result_box.insert(tk.END, f'Precision: {prec*100:.2f}%\n')
            self.result_box.insert(tk.END, f'Confusion Matrix:\n{cm}\n')

            # keep for plotting
            self.normal_train = normal_train
            self.pvc_train = pvc_train

            # auto-plot samples
            self.plot_samples(auto=True)

        except Exception as e:
            messagebox.showerror('Error', str(e))

    def plot_samples(self, auto=False):
        # clear axes
        self.ax1.clear(); self.ax2.clear()
        self.ax1.set_title('Normal Beats (sample)')
        self.ax2.set_title('PVC Beats (sample)')

        if len(self.normal_train) == 0 or len(self.pvc_train) == 0:
            if not auto:
                messagebox.showwarning('No data', 'No beats loaded. Please train the model first.')
            return

        for i in range(min(5, len(self.normal_train))):
            self.ax1.plot(self.normal_train[i], alpha=0.7)
        for i in range(min(5, len(self.pvc_train))):
            self.ax2.plot(self.pvc_train[i], alpha=0.7)

        self.fig.tight_layout()
        self.canvas.draw()

# =====================================================
#                RUN APPLICATION
# =====================================================
if __name__ == '__main__':
    root = tk.Tk()
    app = ECG_GUI(root)
    root.mainloop()