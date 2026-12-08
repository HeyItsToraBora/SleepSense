"""Draws the explanatory diagrams used in README.md (python reports/make_diagrams.py)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).parent / "figures"
INK, INK2 = "#191919", "#666666"
C = {"data": "#257de0", "audio": "#f47230", "image": "#00b894", "video": "#6a4ce2", "model": "#191919", "out": "#008a17"}
plt.rcParams.update({"font.size": 10, "savefig.bbox": "tight", "figure.dpi": 140})


def box(ax, x, y, w, h, title, sub="", color=INK, fill=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=matplotlib.colors.to_rgba(color, fill), ec=color, lw=1.6))
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha="center", va="center", fontweight="bold", color=INK, fontsize=10)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", color=INK2, fontsize=8, linespacing=1.3)


def arrow(ax, a, b, color=INK2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.3,
                                 shrinkA=2, shrinkB=2))


def architecture():
    fig, ax = plt.subplots(figsize=(14, 7.6))
    ax.set_xlim(0, 14); ax.set_ylim(0, 7.6); ax.axis("off")
    cols = [(0.2, "1  INPUT / DATA COLLECTION"), (3.65, "2  PROCESSING (src/)"), (7.1, "3  ANALYSIS & MODELS"), (10.55, "4  APP & OUTCOMES")]
    for x, t in cols:
        ax.text(x + 1.6, 7.3, t, ha="center", fontweight="bold", color=INK2, fontsize=10)
    rows = [
        ("data", "Kaggle: Sleep Health\n& Lifestyle (CSV)", "374 people x 13 cols", "sleep_analysis.py", "clean - split BP - encode\nstatistics - correlation",
         "Disorder-risk NN", "11 -> 16 -> 3 (NumPy)\n90.4 % test accuracy", "Dashboard + Risk Check", "action plan, referral flag"),
        ("audio", "Kaggle: Snoring (WAV)\n+ user recording", "1,000 x 1-s clips", "audio_processing.py", "16 kHz mono - FFT - STFT\nMFCC - ZCR - RMS - BER",
         "Snore-detector NN", "49 -> 32 -> 1 (NumPy)\n98.5 % test accuracy", "Snore Detector", "% time snoring, episodes"),
        ("image", "Spectrogram image\n+ user images", "grey 0-255", "image_processing.py", "blur - Otsu - morphology\nSobel - Prewitt - Canny",
         "Event segmentation", "9 / 9 events found\non demo night", "Image Lab", "all lecture techniques"),
        ("video", "Bedroom video\n(upload / demo)", "frames @ 5 fps", "image_processing.py", "grey - blur - |f(t)-f(t-1)|\nthreshold - dilate - contours",
         "Motion timeline", "movement episodes\n% time moving", "Motion Monitor", "restless-sleep signal"),
    ]
    for i, (k, a, a2, b, b2, c, c2, d, d2) in enumerate(rows):
        y = 5.55 - i * 1.65
        for j, (t, s) in enumerate([(a, a2), (b, b2), (c, c2), (d, d2)]):
            x = cols[j][0]
            box(ax, x, y, 3.2, 1.3, t, s, C[k] if j < 3 else C["out"], 0.12 if j < 3 else 0.10)
            if j < 3:
                arrow(ax, (x + 3.2, y + 0.65), (cols[j + 1][0], y + 0.65), C[k])
    ax.text(7, 0.15, "Risk Check also receives the snoring % from the Snore Detector -> one combined recommendation",
            ha="center", color=INK2, fontsize=9, style="italic")
    fig.savefig(OUT / "00_system_architecture.png"); plt.close(fig)


def audio_pipeline():
    fig, ax = plt.subplots(figsize=(14, 2.6))
    ax.set_xlim(0, 14); ax.set_ylim(0, 2.6); ax.axis("off")
    steps = [("Record / upload", "WAV, 44.1-48 kHz\nmono or stereo"), ("Pre-process", "stereo -> mono\nresample 16 kHz\nnormalise"),
             ("Cut windows", "1 s windows\n0.5 s hop"), ("Extract features", "RMS, ZCR, centroid,\nroll-off, BER,\n20 MFCC (mean+std)"),
             ("Scale", "z-score with\ntraining mean/std"), ("NumPy NN", "49 -> 32 ReLU\n-> sigmoid"), ("Night report", "P(snore) per window\n% snoring, episodes\nflag + advice")]
    w, gap = 1.72, 0.3
    for i, (t, s) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, 0.35, w, 1.9, t, s, C["out"] if i == len(steps) - 1 else C["audio"])
        if i < len(steps) - 1:
            arrow(ax, (x + w, 1.3), (x + w + gap, 1.3), C["audio"])
    fig.savefig(OUT / "14_audio_pipeline.png"); plt.close(fig)


def image_pipeline():
    fig, ax = plt.subplots(figsize=(14, 2.4))
    ax.set_xlim(0, 14); ax.set_ylim(0, 2.4); ax.axis("off")
    steps = [("Spectrogram", "STFT in dB\n0-1 kHz band"), ("To grey image", "clip -80..0 dB\nmap to 0-255"),
             ("Gaussian blur", "5x5 kernel\nremove speckle"), ("Otsu threshold", "histogram valley\nT = 102"),
             ("Morphology", "opening + closing\nclean the mask"), ("Column profile", "active pixels per\ntime column > 25 %"),
             ("Sound events", "start / end times\n-> sent to snore NN")]
    w, gap = 1.72, 0.3
    for i, (t, s) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, 0.3, w, 1.8, t, s, C["out"] if i == len(steps) - 1 else C["image"])
        if i < len(steps) - 1:
            arrow(ax, (x + w, 1.2), (x + w + gap, 1.2), C["image"])
    fig.savefig(OUT / "15_image_pipeline.png"); plt.close(fig)


def network():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(-0.6, 6.0); ax.axis("off")
    layers = [(1.5, 7, "Input layer\n49 audio features\n(MFCCs, ZCR, RMS...)", C["audio"]),
              (6, 8, "Hidden layer\n32 neurons, ReLU\nZ1 = W1·X + b1", C["data"]),
              (10.5, 1, "Output\n1 neuron, sigmoid\nP(snore)", C["out"])]
    pos = []
    for x, n, label, col in layers:
        ys = [2.4] if n == 1 else [0.3 + i * 4.2 / (n - 1) for i in range(n)]
        pos.append([(x, y) for y in ys])
        ax.text(x, -0.45, label, ha="center", va="top", fontsize=9, color=INK)
    for a in pos[0]:
        for b in pos[1]:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#d0d0d0", lw=0.6, zorder=1)
    for a in pos[1]:
        ax.plot([a[0], pos[2][0][0]], [a[1], pos[2][0][1]], color="#d0d0d0", lw=0.8, zorder=1)
    for (x, n, _, col), ps in zip(layers, pos):
        for (px, py) in ps:
            ax.add_patch(Circle((px, py), 0.2, fc=tuple(0.75 + 0.25 * c for c in matplotlib.colors.to_rgb(col)), ec=col, lw=1.6, zorder=3))
        if n > 1:
            ax.text(x, 4.75, "(%d of them shown)" % n, ha="center", color=INK2, fontsize=8)
    ax.text(6, 5.75, "Forward:  X  ->  Z1 = W1·X + b1  ->  A1 = ReLU(Z1)  ->  Z2 = W2·A1 + b2  ->  A2 = sigmoid(Z2)  ->  cross-entropy loss",
            ha="center", color=INK, fontsize=9)
    ax.text(6, 5.35, "Backward:  dZ2 = A2 - Y   ->   dW2 = dZ2·A1ᵀ/m   ->   dZ1 = W2ᵀ·dZ2 * (Z1 > 0)   ->   dW1 = dZ1·Xᵀ/m   ->   W -= learning_rate · dW",
            ha="center", color=INK2, fontsize=9)
    fig.savefig(OUT / "16_neural_network.png"); plt.close(fig)


if __name__ == "__main__":
    architecture(); audio_pipeline(); image_pipeline(); network()
    print("diagrams written to", OUT)
