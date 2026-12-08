"""
SleepSense - full analysis + training pipeline.

Run:  python train.py
Produces:
  data/processed/sleep_clean.csv         cleaned lifestyle data
  data/processed/audio_features.csv      49 audio features x 1000 clips
  models/snore_nn.npz                    NumPy neural network (snoring vs not)
  models/disorder_nn.npz                 NumPy neural network (None / Insomnia / Sleep Apnea)
  reports/metrics.json                   all numbers quoted in the README
  reports/figures/*.png                  visualisations
"""
import json
import glob
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score

from src import audio_processing as ap
from src import image_processing as ip
from src import sleep_analysis as sa
from src.nn_numpy import NumpyNeuralNetwork, one_hot

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIG = ROOT / "reports" / "figures"
for d in (PROC, MODELS, FIG):
    d.mkdir(parents=True, exist_ok=True)

# ---- chart style: one consistent, colour-blind-checked palette ----
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#c9c9c9", "#191919", "#666666"
CLASS_COLORS = {"None": BLUE, "Insomnia": ORANGE, "Sleep Apnea": AQUA}
plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10, "axes.edgecolor": GREY,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
})
METRICS = {}


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


# =====================================================================
# PART 1 - Lifestyle data (Kaggle: Sleep Health and Lifestyle Dataset)
# =====================================================================
def part1_lifestyle():
    raw_path = RAW / "Sleep_health_and_lifestyle_dataset.csv"
    METRICS["lifestyle_quality"] = sa.quality_report(raw_path)
    df = sa.load_clean(raw_path)
    df.to_csv(PROC / "sleep_clean.csv", index=False)
    t = sa.summary_tables(df)
    METRICS["disorder_counts"] = t["disorder_counts"].to_dict()
    METRICS["means_by_disorder"] = t["by_disorder"].to_dict(orient="index")
    METRICS["bmi_vs_disorder_pct"] = t["bmi_vs_disorder"].to_dict(orient="index")
    METRICS["occupation"] = t["occupation"].reset_index().to_dict(orient="records")
    corr = t["correlation"]
    METRICS["corr_with_quality"] = corr["Quality of Sleep"].drop("Quality of Sleep").sort_values().to_dict()
    METRICS["corr_with_disorder"] = corr["Has Disorder"].drop("Has Disorder").sort_values().to_dict()
    METRICS["hypertension_disorder_rate"] = df.groupby("Hypertension (>=130/80)")["Has Disorder"].mean().round(3).to_dict()
    METRICS["short_sleeper_quality"] = df.groupby("Short Sleeper (<7h)")["Quality of Sleep"].mean().round(2).to_dict()

    # Fig 1 - class balance
    fig, ax = plt.subplots(figsize=(5.5, 3))
    c = t["disorder_counts"]
    bars = ax.barh(c.index[::-1], c.values[::-1], color=[CLASS_COLORS[k] for k in c.index[::-1]], height=0.6)
    for b, v in zip(bars, c.values[::-1]):
        ax.text(v + 3, b.get_y() + b.get_height() / 2, f"{v}  ({v/len(df):.0%})", va="center", color=INK)
    ax.set_xlabel("People"); ax.set_title("Who has a sleep disorder? (n = 374)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "01_disorder_distribution.png")

    # Fig 2 - sleep duration vs quality, coloured by disorder
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k in sa.CLASSES:
        s = df[df["Sleep Disorder"] == k]
        jitter = np.random.default_rng(0).normal(0, 0.08, len(s))
        ax.scatter(s["Sleep Duration"], s["Quality of Sleep"] + jitter, s=26, alpha=0.75,
                   color=CLASS_COLORS[k], edgecolor="white", linewidth=0.6, label=k)
    ax.set_xlabel("Sleep duration (hours/night)"); ax.set_ylabel("Sleep quality (1-10)")
    ax.set_title("Longer sleep goes with better quality", loc="left"); ax.legend(frameon=False, title="Disorder")
    save(fig, "02_duration_vs_quality.png")

    # Fig 3 - stress vs quality (box)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    levels = sorted(df["Stress Level"].unique())
    data = [df.loc[df["Stress Level"] == l, "Quality of Sleep"] for l in levels]
    bp = ax.boxplot(data, tick_labels=levels, patch_artist=True, widths=0.55,
                    medianprops=dict(color=INK, linewidth=2))
    for p in bp["boxes"]:
        p.set(facecolor=BLUE, alpha=0.55, edgecolor=BLUE)
    ax.set_xlabel("Stress level (1-10)"); ax.set_ylabel("Sleep quality (1-10)")
    ax.set_title("Higher stress -> worse sleep quality", loc="left")
    save(fig, "03_stress_vs_quality.png")

    # Fig 4 - BMI vs disorder (100% stacked)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    pct = t["bmi_vs_disorder"]
    left = np.zeros(len(pct))
    for k in sa.CLASSES:
        ax.barh(pct.index, pct[k], left=left, color=CLASS_COLORS[k], label=k, height=0.6,
                edgecolor="white", linewidth=2)
        for i, (l, v) in enumerate(zip(left, pct[k])):
            if v >= 8:
                ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", color="white", fontweight="bold")
        left += pct[k].values
    ax.set_xlim(0, 100); ax.set_xlabel("% of people in BMI group"); ax.invert_yaxis()
    ax.set_title("Overweight & obese people mostly have a disorder", loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3)); ax.grid(axis="y", visible=False)
    save(fig, "04_bmi_vs_disorder.png")

    # Fig 5 - correlation heatmap
    cols = ["Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level", "Stress Level",
            "Heart Rate", "Daily Steps", "Systolic BP", "BMI_Level", "Has Disorder"]
    cm = corr.loc[cols, cols]
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right"); ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(cm.iloc[i, j]) > 0.6 else INK)
    ax.grid(False); fig.colorbar(im, fraction=0.04)
    ax.set_title("Correlation matrix (Pearson r)", loc="left")
    save(fig, "05_correlation_heatmap.png")

    # Fig 6 - occupation
    occ = t["occupation"].sort_values("disorder_rate")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(occ.index, occ["disorder_rate"] * 100, color=BLUE, height=0.6)
    for i, (v, n) in enumerate(zip(occ["disorder_rate"] * 100, occ["people"])):
        ax.text(v + 1, i, f"{v:.0f}%  (n={n})", va="center", fontsize=8, color=INK)
    ax.set_xlabel("% with a sleep disorder"); ax.set_xlim(0, 115); ax.grid(axis="y", visible=False)
    ax.set_title("Sleep-disorder rate by occupation", loc="left")
    save(fig, "06_occupation_disorder_rate.png")

    # ---- Model: NumPy neural network, 3 classes ----
    X = df[sa.MODEL_FEATURES].values.astype(float)
    y = df["label"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    scaler = sa.StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    net = NumpyNeuralNetwork(len(sa.MODEL_FEATURES), 16, 3, seed=3)
    net.fit(Xtr_s.T, one_hot(ytr, 3), epochs=600, learning_rate=0.05, batch_size=32, l2=1e-2,
            X_val=Xte_s.T, Y_val=one_hot(yte, 3))
    pred = net.predict(Xte_s.T)
    base = LogisticRegression(max_iter=2000).fit(Xtr_s, ytr)
    METRICS["disorder_model"] = {
        "architecture": f"{len(sa.MODEL_FEATURES)} -> 16 ReLU -> 3 softmax (NumPy, from scratch)",
        "train_size": int(len(ytr)), "test_size": int(len(yte)),
        "nn_test_accuracy": round(accuracy_score(yte, pred), 3),
        "nn_macro_f1": round(f1_score(yte, pred, average="macro"), 3),
        "logreg_baseline_accuracy": round(accuracy_score(yte, base.predict(Xte_s)), 3),
        "majority_class_baseline": round(float(np.mean(yte == 0)), 3),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
        "report": classification_report(yte, pred, target_names=sa.CLASSES, output_dict=True),
    }
    net.save(MODELS / "disorder_nn.npz", extra={"features": sa.MODEL_FEATURES, "classes": sa.CLASSES,
                                                "scaler": scaler.to_dict()})
    # permutation importance (how much accuracy drops when a column is shuffled)
    rng = np.random.default_rng(0)
    base_acc = accuracy_score(yte, pred)
    imp = {}
    for j, f in enumerate(sa.MODEL_FEATURES):
        drops = []
        for _ in range(20):
            Xp = Xte_s.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base_acc - accuracy_score(yte, net.predict(Xp.T)))
        imp[f] = round(float(np.mean(drops)), 4)
    METRICS["disorder_feature_importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    h = pd.DataFrame(net.history)
    axes[0].plot(h["epoch"], h["loss"], color=BLUE, lw=2, label="train")
    axes[0].plot(h["epoch"], h["val_loss"], color=ORANGE, lw=2, label="test")
    axes[0].set_title("Disorder NN - loss", loc="left"); axes[0].set_xlabel("epoch"); axes[0].legend(frameon=False)
    fi = pd.Series(imp).sort_values()
    axes[1].barh(fi.index, fi.values * 100, color=BLUE, height=0.6)
    axes[1].set_title("Permutation importance (accuracy drop, pts)", loc="left"); axes[1].grid(axis="y", visible=False)
    save(fig, "07_disorder_model.png")
    _confusion_fig(METRICS["disorder_model"]["confusion_matrix"], sa.CLASSES, "Disorder NN - test set",
                   "08_disorder_confusion.png")
    return df


def _confusion_fig(cm, labels, title, name):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.grid(False); ax.set_title(title, loc="left")
    save(fig, name)


# =====================================================================
# PART 2 - Audio (Kaggle: Snoring dataset, 500 snore + 500 non-snore clips)
# =====================================================================
def part2_audio():
    files = sorted(glob.glob(str(RAW / "snoring" / "*" / "*.wav")))
    # Lecture 6: inspect how the raw files were digitised
    infos = pd.DataFrame([ap.file_info(f) for f in files])
    METRICS["audio_raw_formats"] = {
        "files": len(files),
        "sampling_rates": infos["sampling_rate_hz"].value_counts().to_dict(),
        "channels": infos["channels"].value_counts().to_dict(),
        "bit_depths": infos["bit_depth"].value_counts().to_dict(),
        "durations_s": infos["duration_s"].round(2).value_counts().to_dict(),
    }
    cache = PROC / "audio_features.csv"
    if cache.exists():
        feats = pd.read_csv(cache)
    else:
        rows, t0 = [], time.time()
        for f in files:
            y, sr = ap.load_audio(f)
            rows.append([os.path.relpath(f, ROOT), int(Path(f).parent.name)] + list(ap.feature_vector(y, sr)))
        feats = pd.DataFrame(rows, columns=["file", "snoring"] + ap.FEATURE_NAMES)
        feats.to_csv(cache, index=False)
        print(f"audio features: {time.time() - t0:.0f}s")

    grp = feats.groupby("snoring")[["rms_mean", "zcr_mean", "centroid_mean", "rolloff_mean", "log_ber_mean"]].mean()
    METRICS["audio_feature_means"] = {("snoring" if k else "non_snoring"): v for k, v in grp.round(3).to_dict(orient="index").items()}

    X = feats[ap.FEATURE_NAMES].values
    y = feats["snoring"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = sa.StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    net = NumpyNeuralNetwork(X.shape[1], 32, 1, seed=1)
    net.fit(Xtr_s.T, ytr[None, :].astype(float), epochs=400, learning_rate=0.05, batch_size=32, l2=1e-2,
            X_val=Xte_s.T, Y_val=yte[None, :].astype(float))
    pred = net.predict(Xte_s.T)
    base = LogisticRegression(max_iter=3000).fit(Xtr_s, ytr)
    cm = confusion_matrix(yte, pred)
    tn, fp, fn, tp = cm.ravel()
    METRICS["snore_model"] = {
        "architecture": f"{X.shape[1]} audio features -> 32 ReLU -> 1 sigmoid (NumPy, from scratch)",
        "train_size": int(len(ytr)), "test_size": int(len(yte)),
        "nn_test_accuracy": round(accuracy_score(yte, pred), 3),
        "sensitivity_snore_recall": round(tp / (tp + fn), 3),
        "specificity": round(tn / (tn + fp), 3),
        "logreg_baseline_accuracy": round(accuracy_score(yte, base.predict(Xte_s)), 3),
        "confusion_matrix": cm.tolist(),
    }
    net.save(MODELS / "snore_nn.npz", extra={"features": ap.FEATURE_NAMES, "scaler": scaler.to_dict(),
                                             "sr": ap.TARGET_SR})

    # Figures: waveform / spectrogram / mel / MFCC for one snore and one non-snore clip
    ex = {"Snoring (1_10.wav)": RAW / "snoring/1/1_10.wav", "Non-snoring (0_10.wav)": RAW / "snoring/0/0_10.wav"}
    fig, axes = plt.subplots(4, 2, figsize=(11, 10))
    for col, (title, f) in enumerate(ex.items()):
        yy, sr = ap.load_audio(f)
        t = np.arange(len(yy)) / sr
        color = ORANGE if col == 0 else BLUE
        axes[0, col].plot(t, yy, color=color, lw=0.6); axes[0, col].set_title(f"{title} - waveform", loc="left")
        axes[0, col].set_xlabel("time (s)")
        fr, mag = ap.fft_spectrum(yy, sr)
        axes[1, col].plot(fr, mag / mag.max(), color=color, lw=0.7); axes[1, col].set_xlim(0, 4000)
        axes[1, col].set_title("FFT magnitude spectrum", loc="left"); axes[1, col].set_xlabel("frequency (Hz)")
        S = ap.spectrogram_db(yy, sr)
        axes[2, col].imshow(S, origin="lower", aspect="auto", cmap="magma",
                            extent=[0, len(yy) / sr, 0, sr / 2]); axes[2, col].set_ylim(0, 4000)
        axes[2, col].set_title("STFT spectrogram (dB)", loc="left"); axes[2, col].grid(False)
        M = ap.frame_features(yy, sr)["mfcc"]
        axes[3, col].imshow(M, origin="lower", aspect="auto", cmap="coolwarm")
        axes[3, col].set_title("MFCCs (20 coefficients)", loc="left"); axes[3, col].grid(False)
        axes[3, col].set_ylabel("coefficient")
    fig.tight_layout()
    save(fig, "09_audio_snore_vs_non.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, col, lab in zip(axes, ["centroid_mean", "zcr_mean", "log_ber_mean"],
                            ["Spectral centroid (Hz)", "Zero-crossing rate", "log10 band-energy ratio (<1kHz / >1kHz)"]):
        for k, c, name in [(0, BLUE, "non-snoring"), (1, ORANGE, "snoring")]:
            ax.hist(feats.loc[feats.snoring == k, col], bins=30, alpha=0.6, color=c, label=name)
        ax.set_title(lab, loc="left", fontsize=9.5)
    axes[0].legend(frameon=False)
    save(fig, "10_audio_feature_distributions.png")
    _confusion_fig(cm, ["non-snore", "snore"], "Snore NN - test set", "11_snore_confusion.png")
    h = pd.DataFrame(net.history)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(h["epoch"], h["acc"], color=BLUE, lw=2, label="train"); ax.plot(h["epoch"], h["val_acc"], color=ORANGE, lw=2, label="test")
    ax.set_ylim(0.5, 1.01); ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.legend(frameon=False)
    ax.set_title("Snore NN - learning curve", loc="left")
    save(fig, "12_snore_learning_curve.png")


# =====================================================================
# PART 3 - Image processing on the spectrogram image of a night recording
# =====================================================================
def part3_image():
    # Build a ~30-second "night" from real dataset clips: quiet room noise between
    # sound events, some events are snores, some are other bedroom sounds.
    sr = ap.TARGET_SR
    rng = np.random.default_rng(7)
    plan = ["1/1_3", "0/0_260", "1/1_77", "1/1_150", "0/0_55", "1/1_201", "0/0_190", "1/1_360", "1/1_410"]
    y, truth = [], []
    for o in plan:
        gap = rng.uniform(1.2, 2.2)
        y.append(rng.normal(0, 0.004, int(gap * sr)))
        t0 = sum(len(a) for a in y) / sr
        clip = ap.load_audio(RAW / "snoring" / f"{o}.wav")[0] * (0.6 if o.startswith("0") else 1.0)
        y.append(clip)
        truth.append({"start": round(t0, 2), "end": round(t0 + 1, 2), "label": "snore" if o.startswith("1") else "other"})
    y.append(rng.normal(0, 0.004, int(1.5 * sr)))
    y = np.concatenate(y).astype(np.float32)
    os.makedirs(ROOT / "assets" / "demo", exist_ok=True)
    import soundfile as sf
    sf.write(ROOT / "assets" / "demo" / "demo_night_recording.wav", y, sr)
    for o in ["1/1_10", "0/0_10"]:
        sf.write(ROOT / "assets" / "demo" / f"clip_{o.replace('/', '_')}.wav", ap.load_audio(RAW / "snoring" / f"{o}.wav")[0], sr)
    S = ap.spectrogram_db(y, sr)
    seg = ip.snore_events_from_spectrogram(S, sr, ap.HOP)
    # Stage 2: each event found by image segmentation is classified by the snore NN
    net = NumpyNeuralNetwork.load(MODELS / "snore_nn.npz")
    scaler = sa.StandardScaler.from_dict(net.extra["scaler"])
    classified = []
    for a, b in seg["events"]:
        mid = (a + b) / 2
        s0 = int(max(0, mid - 0.5) * sr)
        win = y[s0:s0 + sr]
        win = win / (np.abs(win).max() + 1e-9)
        p = float(net.predict_proba(scaler.transform(ap.feature_vector(win, sr)[None, :]).T)[0, 0])
        classified.append({"start": a, "end": b, "p_snore": round(p, 3), "label": "snore" if p > 0.5 else "other"})
    METRICS["spectrogram_segmentation"] = {"otsu_threshold": seg["otsu_T"], "events": classified, "truth": truth}
    gray = seg["gray"]
    panels = [("Spectrogram as grey image (0-1 kHz)", gray), ("Gaussian blur 5x5", ip.gaussian_blur(gray)),
              (f"Otsu threshold (T={seg['otsu_T']}) + open/close", seg["mask"]), ("Sobel gradient", ip.sobel(gray)),
              ("Prewitt (filter2D)", ip.prewitt(gray)), ("Canny edges", ip.canny(gray, 40, 120))]
    fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(11, 13))
    for ax, (tt, im) in zip(axes, panels):
        ax.imshow(im, cmap="gray", aspect="auto", extent=[0, len(y) / sr, 0, 1000]); ax.set_title(tt, loc="left")
        ax.grid(False); ax.set_ylabel("Hz")
    ax = axes[-1]
    tt = np.arange(len(seg["activity"])) * ap.HOP / sr
    for ev in truth:
        ax.axvspan(ev["start"], ev["end"], color=ORANGE if ev["label"] == "snore" else BLUE, alpha=0.18, lw=0)
    ax.plot(tt, seg["activity"], color=BLUE, lw=1.5, label="active-pixel fraction")
    ax.axhline(0.25, color=INK2, ls="--", lw=1, label="event threshold")
    ax.set_xlim(0, len(y) / sr); ax.set_xlabel("time (s)"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("Detected sound events (shading = ground truth: orange snore, blue other sound)", loc="left")
    fig.tight_layout()
    save(fig, "13_spectrogram_image_processing.png")

    # Demo clip for the motion monitor: synthetic test video, clearly labelled.
    make_synthetic_motion_video(ROOT / "assets" / "demo" / "synthetic_bedroom_motion.mp4")
    res = ip.motion_from_video(str(ROOT / "assets" / "demo" / "synthetic_bedroom_motion.mp4"))
    METRICS["motion_demo"] = {"episodes": res["episodes"], "moving_fraction": round(res["moving_fraction"], 3)}


def make_synthetic_motion_video(path, seconds=20, fps=10, size=(320, 240)):
    """SYNTHETIC test clip (not real data): a dim 'bed' with a 'sleeper' blob that turns
    over at t=5s and t=13s. Used only to demonstrate the frame-subtraction module."""
    import cv2
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rng = np.random.default_rng(0)
    for i in range(seconds * fps):
        t = i / fps
        img = np.full((h, w, 3), 35, np.uint8)
        cv2.rectangle(img, (40, 60), (280, 200), (60, 60, 70), -1)          # bed
        cv2.putText(img, "SYNTHETIC TEST CLIP", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
        if 5 <= t < 6.5:
            x = int(110 + 60 * (t - 5) / 1.5)
        elif 6.5 <= t < 13:
            x = 170
        elif 13 <= t < 14:
            x = int(170 - 60 * (t - 13))
        else:
            x = 110 if t < 5 else 110
        cv2.ellipse(img, (x, 130), (55, 28), 0, 0, 360, (150, 140, 130), -1)  # sleeper
        cv2.circle(img, (x - 70, 120), 16, (170, 160, 150), -1)                # head
        noise = rng.normal(0, 3, img.shape)
        vw.write(np.clip(img + noise, 0, 255).astype(np.uint8))
    vw.release()


if __name__ == "__main__":
    part1_lifestyle()
    part2_audio()
    part3_image()
    with open(ROOT / "reports" / "metrics.json", "w") as f:
        json.dump(METRICS, f, indent=2, default=str)
    for k in ("disorder_model", "snore_model"):
        m = METRICS[k]
        print(k, {kk: m[kk] for kk in m if kk.endswith("accuracy") or kk in ("sensitivity_snore_recall", "specificity", "nn_macro_f1")})
    print("segmentation:", METRICS["spectrogram_segmentation"])
    print("motion:", METRICS["motion_demo"])
