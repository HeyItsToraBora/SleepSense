"""
SleepSense - Smart Sleep & Snoring Health Monitor (Streamlit web app)

Run from the project folder:
    streamlit run app/app.py
"""
import io
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import audio_processing as ap          # noqa: E402
from src import image_processing as ip          # noqa: E402
from src import sleep_analysis as sa            # noqa: E402
from src.nn_numpy import NumpyNeuralNetwork     # noqa: E402

st.set_page_config(page_title="SleepSense", page_icon="🌙", layout="wide")

BLUE, ORANGE, AQUA, INK2 = "#257de0", "#f47230", "#00b894", "#666666"
CLASS_COLORS = {"None": BLUE, "Insomnia": ORANGE, "Sleep Apnea": AQUA}
DEMO = ROOT / "assets" / "demo"


# ------------------------------------------------------------------ loaders
@st.cache_data
def load_sleep():
    return sa.load_clean(ROOT / "data" / "raw" / "Sleep_health_and_lifestyle_dataset.csv")


@st.cache_data
def load_metrics():
    p = ROOT / "reports" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource
def load_models():
    snore = NumpyNeuralNetwork.load(ROOT / "models" / "snore_nn.npz")
    disorder = NumpyNeuralNetwork.load(ROOT / "models" / "disorder_nn.npz")
    return snore, disorder


def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2),
                      font=dict(size=12))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    return fig


def show_gray(img, caption):
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if w > 5 * h:                       # very wide spectrogram strips -> make them readable
        img = cv2.resize(img, (w, w // 5), interpolation=cv2.INTER_NEAREST)
    st.image(img, caption=caption, width="stretch", clamp=True)


# ------------------------------------------------------------------ sidebar
PAGES = ["🏠 Overview", "📊 Sleep Data Dashboard", "🎙️ Snore Detector (Audio)",
         "🖼️ Image Lab", "🎥 Sleep Motion Monitor (Video)", "🩺 My Sleep Risk Check"]
st.sidebar.title("🌙 SleepSense")
st.sidebar.caption("Smart Sleep & Snoring Health Monitor")
page = st.sidebar.radio("Go to", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption("Advanced Multimedia - 12th exam project.\n\n"
                   "⚠️ Screening & education tool, not a medical diagnosis.")

metrics = load_metrics()
df = load_sleep()
snore_net, disorder_net = load_models()


# ================================================================== 1. OVERVIEW
if page == PAGES[0]:
    st.title("🌙 SleepSense")
    st.subheader("Detect snoring and sleep-disorder risk at home using audio, image, video and data analysis")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("""
**Problem.** Sleep apnea and insomnia are very common but most people never get tested:
a sleep-lab study (polysomnography) is expensive, has long waiting lists, and is done in an
unfamiliar room for one night only. Loud, regular snoring is the most common warning sign of
obstructive sleep apnea, yet the person snoring usually doesn't know how often it happens.

**Solution.** SleepSense turns a phone recording and a few lifestyle answers into a
screening report:

1. **🎙️ Audio** - a night recording is cut into 1-second windows; each window is
   described by MFCCs, zero-crossing rate, RMS energy, spectral centroid and band-energy ratio,
   then classified *snore / not snore* by a neural network written from scratch in NumPy.
2. **🖼️ Image** - the spectrogram is treated as an image; blur + Otsu thresholding segments the
   sound events, Sobel / Prewitt / Canny show their edges.
3. **🎥 Video** - optional bedroom camera: frame subtraction measures restless movement.
4. **📊 Data** - 374 people (Kaggle) show which lifestyle factors go with sleep disorders;
   a second NumPy network estimates *None / Insomnia / Sleep Apnea* risk.
5. **🩺 Action** - a personal report with concrete next steps and a "see a doctor" flag.
""")
    with c2:
        sm, dm = metrics.get("snore_model", {}), metrics.get("disorder_model", {})
        st.metric("Snore detector accuracy (held-out 200 clips)", f"{sm.get('nn_test_accuracy', 0):.1%}")
        st.metric("Snore sensitivity / specificity",
                  f"{sm.get('sensitivity_snore_recall', 0):.0%} / {sm.get('specificity', 0):.0%}")
        st.metric("Disorder-risk model accuracy (94 test people)", f"{dm.get('nn_test_accuracy', 0):.1%}",
                  help=f"Majority-class baseline: {dm.get('majority_class_baseline', 0):.1%}")
        st.metric("Lifestyle records / audio clips analysed", "374 / 1,000")
    st.markdown("#### Who is it for?")
    st.markdown("""
- **Adults who snore** (and their partners) who want to know *how much* before booking a sleep study.
- **High-risk groups found in the data**: overweight / obese people, people with high blood pressure,
  short sleepers (<7 h) and high-stress jobs (sales, nursing).
- **GPs and sleep clinics**, as a cheap pre-screening step to prioritise who gets a full sleep study.
""")
    st.markdown("#### Data sources (Kaggle)")
    st.markdown("""
| Dataset | Content | Used for |
|---|---|---|
| [Sleep Health and Lifestyle](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset) | 374 people x 13 columns | dashboard, disorder-risk NN |
| [Snoring](https://www.kaggle.com/datasets/tareqkhanemu/snoring) (Tareq Khan) | 500 snore + 500 non-snore 1-s WAV clips | audio analysis, snore NN |
""")
    st.image(str(ROOT / "reports" / "figures" / "13_spectrogram_image_processing.png"),
             caption="Image processing applied to the spectrogram of a 27-second night recording")


# ================================================================== 2. DASHBOARD
elif page == PAGES[1]:
    st.title("📊 Sleep Health & Lifestyle - analysis")
    with st.expander("Data cleaning steps (Lecture 1: knowledge-discovery process)"):
        q = metrics.get("lifestyle_quality", {})
        st.markdown(f"""
- **Rows / columns:** {q.get('rows')} / {q.get('columns')}
- **Missing values:** `Sleep Disorder` empty for {q.get('missing_per_column', {}).get('Sleep Disorder')} people → means *no disorder* → filled with **"None"**.
- **Inconsistent categories:** `Normal Weight` (21) and `Normal` (195) merged into **Normal**.
- **Transformation:** `Blood Pressure` text like `126/83` split into numeric **Systolic** and **Diastolic**.
- **New features:** BMI level (0/1/2), Gender_Male, Has Disorder, Short sleeper (<7 h), Hypertension (≥130/80), Age group.
- **Note:** {q.get('duplicate_rows_excluding_id')} rows repeat another row except for the ID - the Kaggle data is partly synthetic, so results are a demonstration and must be validated on clinical data.
""")
    f1, f2, f3 = st.columns(3)
    g = f1.multiselect("Gender", sorted(df["Gender"].unique()), default=sorted(df["Gender"].unique()))
    ages = f2.slider("Age", int(df.Age.min()), int(df.Age.max()), (int(df.Age.min()), int(df.Age.max())))
    occ = f3.multiselect("Occupation", sorted(df["Occupation"].unique()), default=[])
    d = df[df.Gender.isin(g) & df.Age.between(*ages)]
    if occ:
        d = d[d.Occupation.isin(occ)]
    if d.empty:
        st.warning("No people match the filters.")
        st.stop()

    k = st.columns(5)
    k[0].metric("People", len(d))
    k[1].metric("With a sleep disorder", f"{d['Has Disorder'].mean():.0%}")
    k[2].metric("Avg sleep", f"{d['Sleep Duration'].mean():.1f} h")
    k[3].metric("Avg quality", f"{d['Quality of Sleep'].mean():.1f} / 10")
    k[4].metric("Avg stress", f"{d['Stress Level'].mean():.1f} / 10")

    c1, c2 = st.columns(2)
    cnt = d["Sleep Disorder"].value_counts().reindex(sa.CLASSES).fillna(0).reset_index()
    cnt.columns = ["Sleep Disorder", "People"]
    fig = px.bar(cnt, x="People", y="Sleep Disorder", orientation="h", color="Sleep Disorder",
                 color_discrete_map=CLASS_COLORS, text="People", title="Sleep disorder distribution")
    c1.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")
    fig = px.scatter(d, x="Sleep Duration", y="Quality of Sleep", color="Sleep Disorder",
                     color_discrete_map=CLASS_COLORS, category_orders={"Sleep Disorder": sa.CLASSES},
                     hover_data=["Age", "Occupation", "Stress Level"], title="Sleep duration vs quality")
    fig.update_traces(marker=dict(size=9, opacity=0.75, line=dict(width=1, color="white")))
    c2.plotly_chart(style(fig), width="stretch")

    c1, c2 = st.columns(2)
    fig = px.box(d, x="Stress Level", y="Quality of Sleep", title="Stress level vs sleep quality",
                 color_discrete_sequence=[BLUE])
    c1.plotly_chart(style(fig), width="stretch")
    pct = (pd.crosstab(d["BMI Category"], d["Sleep Disorder"], normalize="index") * 100).reindex(
        index=[b for b in sa.BMI_ORDER if b in d["BMI Category"].unique()],
        columns=sa.CLASSES).fillna(0).round(1).reset_index().melt(id_vars="BMI Category", value_name="%")
    fig = px.bar(pct, x="%", y="BMI Category", color="Sleep Disorder", orientation="h",
                 color_discrete_map=CLASS_COLORS, text="%", title="Disorder share inside each BMI group")
    fig.update_traces(texttemplate="%{text:.0f}%", marker_line_color="white", marker_line_width=2)
    c2.plotly_chart(style(fig), width="stretch")

    c1, c2 = st.columns(2)
    o = (d.groupby("Occupation").agg(people=("Person ID", "count"), disorder_rate=("Has Disorder", "mean"),
                                     sleep_h=("Sleep Duration", "mean"), stress=("Stress Level", "mean"))
         .sort_values("disorder_rate").reset_index())
    o["disorder_rate"] = (o["disorder_rate"] * 100).round(0)
    fig = px.bar(o, x="disorder_rate", y="Occupation", orientation="h", hover_data=["people", "sleep_h", "stress"],
                 title="% with a sleep disorder by occupation", color_discrete_sequence=[BLUE])
    c1.plotly_chart(style(fig, 420).update_xaxes(title="%"), width="stretch")
    cols = ["Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level", "Stress Level",
            "Heart Rate", "Daily Steps", "Systolic BP", "BMI_Level", "Has Disorder"]
    fig = px.imshow(d[cols].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, title="Correlation matrix")
    c2.plotly_chart(style(fig, 420), width="stretch")

    st.markdown("#### Key findings")
    hr = metrics.get("hypertension_disorder_rate", {})
    ss = metrics.get("short_sleeper_quality", {})
    st.markdown(f"""
- **Weight is the strongest signal:** BMI level correlates **r = {metrics['corr_with_disorder']['BMI_Level']:.2f}** with having a disorder; ~87% of overweight and 100% of obese people have one, vs ~7% of normal-weight people.
- **Blood pressure:** {float(hr.get('1', 0)):.0%} of people with BP ≥ 130/80 have a disorder vs {float(hr.get('0', 0)):.0%} below it.
- **Sleep duration drives quality** (r = {metrics['corr_with_quality']['Sleep Duration']:.2f}); short sleepers (<7 h) rate quality {ss.get('1')} vs {ss.get('0')}.
- **Stress destroys quality** (r = {metrics['corr_with_quality']['Stress Level']:.2f}).
- **Riskiest jobs:** salespeople (94%) and nurses (88%) - good targets for workplace screening.
""")
    with st.expander("Show the data table"):
        st.dataframe(d, width="stretch")
        st.download_button("Download filtered CSV", d.to_csv(index=False), "sleep_filtered.csv")


# ================================================================== 3. AUDIO
elif page == PAGES[2]:
    st.title("🎙️ Snore Detector")
    st.caption("Upload a WAV recording (any length), record with your microphone, or use a demo file.")
    src = st.radio("Audio source", ["Demo night recording (27 s)", "Demo snore clip", "Demo non-snore clip",
                                    "Upload a WAV file", "Record with microphone"], horizontal=True)
    data = None
    if src.startswith("Demo night"):
        data = (DEMO / "demo_night_recording.wav").read_bytes()
    elif src == "Demo snore clip":
        data = (DEMO / "clip_1_1_10.wav").read_bytes()
    elif src == "Demo non-snore clip":
        data = (DEMO / "clip_0_0_10.wav").read_bytes()
    elif src.startswith("Upload"):
        up = st.file_uploader("WAV file", type=["wav"])
        data = up.read() if up else None
    else:
        rec = st.audio_input("Record (snore, breathe, talk...)") if hasattr(st, "audio_input") else None
        data = rec.read() if rec else None
    if not data:
        st.info("Choose or provide some audio to analyse.")
        st.stop()

    st.audio(data, format="audio/wav")
    info = ap.file_info(data)
    st.markdown("##### 1 · Digital audio properties (Lecture 6)")
    cols = st.columns(6)
    for c, (k_, lab) in zip(cols, [("sampling_rate_hz", "Sampling rate (Hz)"), ("bit_depth", "Bit depth"),
                                   ("channels", "Channels"), ("duration_s", "Duration (s)"),
                                   ("bit_rate_kbps", "Bit rate (kbps)"), ("uncompressed_size_kb", "Size (KB)")]):
        c.metric(lab, info[k_])
    st.caption(f"Size = sampling rate × bit depth × channels × duration ÷ 8. "
               f"Pre-processing: stereo→mono, resampled to {ap.TARGET_SR} Hz, peak-normalised.")

    y, sr = ap.load_audio(data)
    t = np.arange(len(y)) / sr
    step = max(1, len(y) // 8000)

    st.markdown("##### 2 · Snoring detection (NumPy neural network, 1-s windows)")
    scaler = sa.StandardScaler.from_dict(snore_net.extra["scaler"])
    wins = ap.split_into_windows(y, sr, 1.0, 0.5)
    rows = []
    for start, w in wins:
        rms = float(np.sqrt(np.mean(w ** 2)))
        p = float(snore_net.predict_proba(scaler.transform(
            ap.feature_vector(w / (np.abs(w).max() + 1e-9), sr)[None, :]).T)[0, 0])
        rows.append({"start_s": start, "p_snore": p, "rms": rms})
    res = pd.DataFrame(rows)
    silent = res["rms"] < 0.02                     # quiet windows can't be snores
    res.loc[silent, "p_snore"] = 0.0
    res["snoring"] = res["p_snore"] > 0.5
    snore_pct = res["snoring"].mean()
    minutes = max(len(y) / sr / 60, 1 / 60)
    episodes = int((res["snoring"].astype(int).diff().fillna(res["snoring"].astype(int)) == 1).sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Time spent snoring", f"{snore_pct:.0%}")
    m2.metric("Snore episodes", episodes)
    m3.metric("Episodes per minute", f"{episodes / minutes:.1f}")
    st.session_state["snore_pct"] = snore_pct
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t[::step], y=y[::step], line=dict(color="#9aa4b1", width=1), name="waveform", yaxis="y2"))
    fig.add_trace(go.Bar(x=res["start_s"] + 0.5, y=res["p_snore"], width=0.45, name="P(snore)",
                         marker_color=np.where(res["snoring"], ORANGE, BLUE)))
    fig.update_layout(yaxis=dict(title="P(snore)", range=[0, 1.05]), yaxis2=dict(overlaying="y", visible=False),
                      title="Snore probability per window (orange = snoring)", xaxis_title="time (s)")
    st.plotly_chart(style(fig, 320), width="stretch")
    if snore_pct > 0.3:
        st.error("🔴 Frequent snoring detected. Combined with daytime sleepiness, high blood pressure or a BMI ≥ 25 "
                 "this is a reason to ask a doctor about a sleep-apnea test.")
    elif snore_pct > 0.1:
        st.warning("🟠 Occasional snoring detected. Try side-sleeping, avoid alcohol before bed, and record again.")
    else:
        st.success("🟢 Little or no snoring detected in this recording.")

    st.markdown("##### 3 · Time & frequency analysis (Lecture 7)")
    feats = ap.frame_features(y, sr)
    ft = np.arange(len(feats["rms"])) * ap.HOP / sr
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=t[::step], y=y[::step], line=dict(color=BLUE, width=1)))
    c1.plotly_chart(style(fig, 260).update_layout(title="Waveform (amplitude vs time)", xaxis_title="s"), width="stretch")
    fr, mag = ap.fft_spectrum(y, sr)
    keep = fr <= 4000
    fig = go.Figure(go.Scatter(x=fr[keep][::max(1, keep.sum() // 4000)], y=(mag[keep] / mag.max())[::max(1, keep.sum() // 4000)],
                               line=dict(color=ORANGE, width=1)))
    c2.plotly_chart(style(fig, 260).update_layout(title="FFT spectrum (0-4 kHz)", xaxis_title="Hz"), width="stretch")
    c1, c2 = st.columns(2)
    S = ap.spectrogram_db(y, sr)
    fr_ax = np.linspace(0, sr / 2, S.shape[0])
    k4 = fr_ax <= 4000
    fig = px.imshow(S[k4], origin="lower", aspect="auto", color_continuous_scale="magma",
                    x=ft[:S.shape[1]], y=fr_ax[k4], labels=dict(x="time (s)", y="Hz", color="dB"))
    c1.plotly_chart(style(fig, 300).update_layout(title="STFT spectrogram"), width="stretch")
    fig = px.imshow(feats["mfcc"], origin="lower", aspect="auto", color_continuous_scale="RdBu_r",
                    x=ft[:feats["mfcc"].shape[1]], labels=dict(x="time (s)", y="MFCC #"))
    c2.plotly_chart(style(fig, 300).update_layout(title="MFCCs"), width="stretch")
    fig = go.Figure()
    for name, arr, col in [("RMS energy", feats["rms"] / (feats["rms"].max() + 1e-9), BLUE),
                           ("Zero-crossing rate", feats["zcr"] / (feats["zcr"].max() + 1e-9), ORANGE),
                           ("Spectral centroid", feats["centroid"] / (feats["centroid"].max() + 1e-9), AQUA)]:
        fig.add_trace(go.Scatter(x=ft, y=arr, name=name, line=dict(color=col, width=1.6)))
    st.plotly_chart(style(fig, 280).update_layout(title="Frame features (each scaled 0-1)", xaxis_title="s"),
                    width="stretch")
    st.caption("Snores are low-pitched: they have a lower zero-crossing rate and spectral centroid and most of "
               "their energy below 1 kHz (high band-energy ratio).")

    st.markdown("##### 4 · Spectrogram as an image → event segmentation (Lectures 4 & OpenCV)")
    seg = ip.snore_events_from_spectrogram(S, sr, ap.HOP)
    c1, c2 = st.columns(2)
    with c1:
        show_gray(np.ascontiguousarray(seg["gray"]), "Low band 0-1 kHz as a grey image")
        show_gray(ip.canny(seg["gray"], 40, 120), "Canny edges")
    with c2:
        show_gray(seg["mask"], f"Gaussian blur + Otsu threshold (T = {seg['otsu_T']}) + morphology")
        show_gray(ip.prewitt(seg["gray"]), "Prewitt gradient")
    if seg["events"]:
        ev = pd.DataFrame(seg["events"], columns=["start (s)", "end (s)"])
        st.write(f"**{len(ev)} sound events** segmented from the image:")
        st.dataframe(ev, width="stretch", hide_index=True)


# ================================================================== 4. IMAGE LAB
elif page == PAGES[3]:
    st.title("🖼️ Image Lab")
    st.caption("Every image technique from the lectures, applied to an image you choose. "
               "Default: the spectrogram of the demo night recording.")
    up = st.file_uploader("Upload an image (jpg / png) - e.g. a sleep-tracker screenshot or a bedroom photo",
                          type=["jpg", "jpeg", "png", "bmp"])
    if up:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
    else:
        y, sr = ap.load_audio(str(DEMO / "demo_night_recording.wav"))
        S = ap.spectrogram_db(y, sr)
        fr_ax = np.linspace(0, sr / 2, S.shape[0])
        g = ip.to_uint8(np.flipud(np.clip(S[fr_ax <= 2000], -80, 0)))
        img = cv2.applyColorMap(cv2.resize(g, (900, 300)), cv2.COLORMAP_MAGMA)
    h, w = img.shape[:2]
    if w > 1000:
        img = cv2.resize(img, (1000, int(h * 1000 / w)))
    gray = ip.to_gray(img)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    tabs = st.tabs(["Fundamentals", "Histogram", "Smoothing", "Thresholding", "Segmentation", "Edges", "Algebra", "Compression"])
    with tabs[0]:
        c1, c2, c3 = st.columns(3)
        c1.image(rgb, caption=f"Original colour image {img.shape[1]}×{img.shape[0]}, 3 channels (B,G,R)", width="stretch")
        c2.image(gray, caption="Grayscale (cv2.COLOR_BGR2GRAY), 1 channel", width="stretch")
        b, g_, r = cv2.split(img)
        c3.image(r, caption="Red channel only", width="stretch")
        f = st.slider("Sampling: keep 1 of every N pixels", 1, 32, 8)
        lv = st.select_slider("Quantisation: grey levels", [2, 4, 8, 16, 32, 64, 128, 256], 8)
        c1, c2 = st.columns(2)
        c1.image(ip.downsample(gray, f), caption=f"Down-sampled ×{f} (fewer samples = pixelation)", width="stretch")
        c2.image(ip.quantize(gray, lv).astype(np.uint8), caption=f"{lv} grey levels ({int(np.log2(lv))} bits/pixel)", width="stretch")
    with tabs[1]:
        eq = ip.equalize(gray)
        c1, c2 = st.columns(2)
        c1.image(gray, caption="Before", width="stretch")
        c2.image(eq, caption="Histogram equalisation", width="stretch")
        hist = pd.DataFrame({"grey level": np.arange(256), "before": ip.histogram(gray), "after": ip.histogram(eq)})
        fig = px.line(hist, x="grey level", y=["before", "after"], color_discrete_sequence=[BLUE, ORANGE],
                      title="Grey-level histogram")
        st.plotly_chart(style(fig, 300), width="stretch")
    with tabs[2]:
        k = st.slider("Kernel size", 1, 31, 7, step=2)
        noisy = np.clip(gray.astype(int) + np.random.default_rng(0).normal(0, 25, gray.shape), 0, 255).astype(np.uint8)
        c1, c2, c3 = st.columns(3)
        c1.image(noisy, caption="Image + Gaussian noise (image addition)", width="stretch")
        c2.image(ip.gaussian_blur(noisy, k), caption=f"Gaussian blur {k}×{k}", width="stretch")
        c3.image(ip.median_blur(noisy, k), caption=f"Median blur {k}×{k}", width="stretch")
    with tabs[3]:
        T = st.slider("Global threshold T", 0, 255, 127)
        p = st.slider("P-tile: object area fraction", 0.05, 0.9, 0.2)
        t1, t2 = st.slider("Double threshold T1 < pixel ≤ T2", 0, 255, (80, 180))
        Tm, mean_img = ip.threshold_mean(gray)
        Tp, pt_img = ip.threshold_ptile(gray, p)
        To, otsu_img = ip.threshold_otsu(gray)
        imgs = [(ip.threshold_global(gray, T), f"Global T={T}"), (mean_img, f"Mean technique T={Tm}"),
                (pt_img, f"P-tile T={Tp}"), (otsu_img, f"Otsu (histogram-dependent) T={To}"),
                (ip.threshold_adaptive(gray), "Adaptive / dynamic T(x,y)"), (ip.threshold_double(gray, t1, t2), "Double threshold")]
        for i in range(0, 6, 3):
            cs = st.columns(3)
            for c, (im, cap) in zip(cs, imgs[i:i + 3]):
                c.image(im, caption=cap, width="stretch")
    with tabs[4]:
        k = st.slider("K-means: number of clusters K", 2, 8, 3)
        c1, c2 = st.columns(2)
        c1.image(cv2.cvtColor(ip.kmeans_segment(img, k), cv2.COLOR_BGR2RGB), caption=f"K-means colour segmentation, K={k}", width="stretch")
        sy = st.slider("Region-growing seed row", 0, gray.shape[0] - 1, gray.shape[0] // 2)
        sx = st.slider("Region-growing seed column", 0, gray.shape[1] - 1, gray.shape[1] // 2)
        th = st.slider("Homogeneity |f(seed) - f(p)| ≤", 1, 60, 15)
        small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2))
        mask = ip.region_grow(small, (sy // 2, sx // 2), th)
        vis = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
        vis[mask > 0] = (0.5 * vis[mask > 0] + [0, 92, 120]).astype(np.uint8)
        cv2.circle(vis, (sx // 2, sy // 2), 4, (255, 60, 60), -1)
        c2.image(vis, caption=f"Region growing from seed ({sy},{sx}): {int((mask > 0).sum())} pixels", width="stretch")
    with tabs[5]:
        lo, hi = st.slider("Canny thresholds (weak, strong)", 0, 300, (50, 150))
        cs = st.columns(4)
        cs[0].image(ip.sobel(gray), caption="Sobel |G|", width="stretch")
        cs[1].image(ip.prewitt(gray), caption="Prewitt (NumPy kernels + filter2D)", width="stretch")
        cs[2].image(ip.laplacian(gray), caption="Laplacian", width="stretch")
        cs[3].image(ip.canny(gray, lo, hi), caption="Canny (blur→Sobel→NMS→hysteresis)", width="stretch")
    with tabs[6]:
        shifted = np.roll(gray, 15, axis=1)
        _, binm = ip.threshold_otsu(gray)
        cs = st.columns(4)
        cs[0].image(cv2.add(gray, 60), caption="Addition (+60 brightness)", width="stretch")
        cs[1].image(ip.subtract(gray, shifted), caption="|image - shifted image| (motion)", width="stretch")
        cs[2].image(ip.logical_and(gray, binm), caption="AND with Otsu mask (ROI)", width="stretch")
        cs[3].image(cv2.bitwise_not(gray), caption="NOT (negative)", width="stretch")
    with tabs[7]:
        q = st.slider("JPEG quality", 1, 100, 30)
        dec, inf = ip.jpeg_compress(img, q)
        png = ip.png_compress(img)
        c1, c2 = st.columns(2)
        c1.image(cv2.cvtColor(dec, cv2.COLOR_BGR2RGB), caption=f"JPEG q={q} (lossy)", width="stretch")
        c2.markdown(f"""
| | Raw | JPEG q={q} (lossy) | PNG (lossless) |
|---|---|---|---|
| Size | {inf['raw_bytes']/1024:.0f} KB | {inf['compressed_bytes']/1024:.1f} KB | {png['compressed_bytes']/1024:.1f} KB |
| Compression ratio | 1 : 1 | **{inf['compression_ratio']} : 1** | **{png['compression_ratio']} : 1** |
| Quality (PSNR) | - | {inf['psnr_db']} dB | ∞ (identical) |
""")


# ================================================================== 5. VIDEO
elif page == PAGES[4]:
    st.title("🎥 Sleep Motion Monitor")
    st.caption("Restless sleep = many body movements. Frame subtraction (Lecture 5) finds them: "
               "grey → Gaussian blur → |frame(t) − frame(t−1)| → threshold → dilate → contours.")
    choice = st.radio("Video", ["Synthetic demo clip (20 s)", "Upload a video"], horizontal=True)
    path = None
    if choice.startswith("Synthetic"):
        path = str(DEMO / "synthetic_bedroom_motion.mp4")
        st.info("The demo clip is a **synthetic test video** (a drawn 'sleeper' that turns over twice). "
                "Upload your own night-camera video to analyse a real one.")
    else:
        up = st.file_uploader("Video (mp4 / avi / mov)", type=["mp4", "avi", "mov", "mkv"])
        if up:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
            tmp.write(up.read()); tmp.close()
            path = tmp.name
    if not path:
        st.stop()
    c1, c2 = st.columns(2)
    thr = c1.slider("Pixel-difference threshold", 5, 80, 25)
    area = c2.slider("Min. moving area (% of frame)", 0.05, 5.0, 0.2) / 100
    res = ip.motion_from_video(path, diff_thresh=thr, min_area_frac=area)
    if len(res["scores"]) == 0:
        st.error("Could not read frames from this video.")
        st.stop()
    m = st.columns(3)
    m[0].metric("Movement episodes", len(res["episodes"]))
    m[1].metric("Time moving", f"{res['moving_fraction']:.0%}")
    m[2].metric("Frames analysed", len(res["scores"]))
    fig = go.Figure(go.Scatter(x=res["times"], y=res["scores"] * 100, fill="tozeroy", line=dict(color=BLUE)))
    fig.add_hline(y=area * 100, line_dash="dash", line_color=INK2, annotation_text="movement threshold")
    st.plotly_chart(style(fig, 300).update_layout(title="Moving pixels per frame (%)", xaxis_title="time (s)"),
                    width="stretch")
    if res["episodes"]:
        st.dataframe(pd.DataFrame(res["episodes"], columns=["start (s)", "end (s)"]), hide_index=True)
    for ex in res["examples"][:2]:
        cs = st.columns(3)
        cs[0].image(cv2.cvtColor(ex["frame"], cv2.COLOR_BGR2RGB), caption=f"t = {ex['time']:.1f}s - detected movement", width="stretch")
        cs[1].image(ip.to_uint8(ex["diff"]), caption="Difference image |f(t) − f(t−1)|", width="stretch")
        cs[2].image(ex["mask"], caption="Thresholded + dilated mask", width="stretch")


# ================================================================== 6. RISK CHECK
elif page == PAGES[5]:
    st.title("🩺 My Sleep Risk Check")
    st.caption("Answer a few questions. A NumPy neural network trained on the Kaggle data estimates your risk.")
    with st.form("risk"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 18, 90, 35)
        gender = c1.selectbox("Gender", ["Male", "Female"])
        bmi = c1.selectbox("BMI category", sa.BMI_ORDER, help="BMI = weight(kg) / height(m)². Normal < 25, Overweight 25-30, Obese ≥ 30")
        dur = c2.slider("Average sleep (hours)", 4.0, 10.0, 7.0, 0.1)
        qual = c2.slider("Sleep quality (1-10)", 1, 10, 7)
        stress = c2.slider("Stress level (1-10)", 1, 10, 5)
        act = c3.slider("Physical activity (min/day)", 0, 120, 45)
        steps = c3.number_input("Daily steps", 0, 30000, 6000, 500)
        hr = c3.number_input("Resting heart rate (bpm)", 40, 120, 70)
        sys_bp = c1.number_input("Systolic BP", 90, 200, 120)
        dia_bp = c2.number_input("Diastolic BP", 50, 130, 80)
        snore_pct = c3.slider("Snoring in last recording (% of time)", 0, 100,
                              int(st.session_state.get("snore_pct", 0) * 100),
                              help="Filled in automatically after you use the Snore Detector")
        ok = st.form_submit_button("Analyse my sleep")
    if ok:
        x = np.array([[age, gender == "Male", dur, qual, act, stress, sa.BMI_ORDER.index(bmi), sys_bp, dia_bp, hr, steps]], float)
        sc = sa.StandardScaler.from_dict(disorder_net.extra["scaler"])
        p = disorder_net.predict_proba(sc.transform(x).T).ravel()
        res = pd.DataFrame({"Outcome": sa.CLASSES, "Probability": p})
        fig = px.bar(res, x="Probability", y="Outcome", orientation="h", color="Outcome", color_discrete_map=CLASS_COLORS,
                     text=res["Probability"].map("{:.0%}".format), range_x=[0, 1], title="Estimated risk (model)")
        c1, c2 = st.columns([2, 3])
        c1.plotly_chart(style(fig, 260).update_layout(showlegend=False), width="stretch")
        actions = []
        if dur < 7:
            actions.append(f"⏰ You sleep {dur:.1f} h. Adults need 7-9 h; in the data, people under 7 h rate quality ~2 points lower. Fix a bedtime that gives 7+ h.")
        if stress >= 7:
            actions.append("🧘 High stress is the strongest single predictor of poor quality (r = −0.90). Try a 10-min wind-down routine (breathing, no screens).")
        if bmi != "Normal":
            actions.append("⚖️ Overweight/obese people in the data had a disorder ~87-100% of the time. Even 5-10% weight loss reduces snoring and apnea severity.")
        if sys_bp >= 130 or dia_bp >= 80:
            actions.append("🩸 Blood pressure ≥ 130/80: 46% of such people had a disorder vs 5% below it. Get BP checked; untreated apnea raises BP.")
        if act < 30:
            actions.append("🚶 Move more: aim for 30+ minutes of activity a day.")
        if snore_pct >= 30:
            actions.append("😴 Frequent snoring was recorded. Sleep on your side, avoid alcohol and sedatives before bed, and re-record for several nights.")
        refer = (p[2] > 0.5) or (snore_pct >= 30 and (bmi != "Normal" or sys_bp >= 130)) or p[1] > 0.5
        with c2:
            top = sa.CLASSES[int(p.argmax())]
            if refer:
                st.error(f"**Recommendation: talk to a doctor about a sleep study.** Most likely pattern: **{top}**.")
            elif top != "None":
                st.warning(f"Some risk signs for **{top}**. Follow the steps below and re-check in 2-4 weeks.")
            else:
                st.success("Low risk profile. Keep your current habits.")
            st.markdown("**Your action plan**")
            for a in actions or ["✅ No specific risk factors found in your answers."]:
                st.markdown(f"- {a}")
        st.caption("Model: 11 inputs → 16 ReLU → 3 softmax, trained from scratch in NumPy on 280 people, "
                   f"test accuracy {metrics.get('disorder_model', {}).get('nn_test_accuracy', 0):.0%}. "
                   "Screening only - not a diagnosis.")
