# 🌙 SleepSense: Smart Sleep & Snoring Health Monitor

**Advanced Multimedia (Dr. Wessam Samir), 12th exam project**

> *Q1: Using multimedia tools, design and develop an application aimed at solving a specific problem or
> enhancing the accuracy and efficiency of existing solutions within the healthcare and personal wellness sector.*

SleepSense is a working **web application** (Python + Streamlit). It screens people at home for
**snoring and sleep-disorder risk** (sleep apnea, insomnia) and uses all four media types from the course:

| Media | What SleepSense does with it | Lecture |
|---|---|---|
| 📈 **Data** (text/numbers) | Cleans and analyses 374 lifestyle records, then runs a risk-prediction neural network | 1, 2 |
| 🎙️ **Audio** | Detects snoring in a night recording (sampling, FFT, spectrogram, MFCC, ZCR, energy) | 6, 7 |
| 🖼️ **Image** | Treats the spectrogram as an image and segments sound events (blur, Otsu threshold, Sobel, Prewitt, Canny). There is also a full Image Lab | 3, 4, 5, OpenCV sections |
| 🎥 **Video** | Detects restless body movement during sleep with frame subtraction | 5 |

### 🗺️ How it all fits together
![System architecture](reports/figures/00_system_architecture.png)

### 📸 The app at a glance
| Snore Detector | Sleep Data Dashboard |
|---|---|
| ![](reports/screenshots/app_snore_detector.png) | ![](reports/screenshots/app_dashboard.png) |

### 🔢 Results at a glance
| 🎙️ Snore detector | 🩺 Disorder-risk model | 🖼️ Event segmentation | 📈 Data analysed |
|:---:|:---:|:---:|:---:|
| **98.5 %** accuracy<br>99 % sensitivity · 98 % specificity | **90.4 %** accuracy<br>(baseline 58.5 %) | **9 / 9** sound events found<br>and classified correctly | **374** people<br>**1,000** audio clips |

---

## Contents
1. [Problem statement](#1-problem-statement)
2. [Target audience](#2-target-audience)
3. [Data collection](#3-data-collection)
4. [Data analysis](#4-data-analysis)
5. [Data visualization](#5-data-visualization)
6. [Actionable outcomes](#6-actionable-outcomes)
7. [The application](#7-the-application)
8. [How to run it](#8-how-to-run-it)
9. [Project structure](#9-project-structure)
10. [Requirements checklist](#10-requirements-checklist)
11. [Limitations & future work](#11-limitations--future-work)

---

## 1. Problem statement

Sleep disorders are common, and most people who have one never get it diagnosed.

* **Obstructive sleep apnea (OSA)**: the airway closes again and again during sleep. Untreated, it is
  linked to high blood pressure, heart disease, stroke, diabetes and road accidents caused by daytime sleepiness.
* **Insomnia**: difficulty falling or staying asleep. It is linked to stress, depression and lower productivity.

The standard test is **polysomnography**, a full night in a sleep lab. It is **expensive**, has
**long waiting lists**, needs **specialist staff**, and records only **one night** in an unfamiliar bed.
As a result, most people at risk are never tested.

**Loud, regular snoring is the most common early warning sign of sleep apnea**, but the person
who snores usually doesn't know how often it happens.

**The problem SleepSense solves:** there is no cheap, at-home way to answer two questions:
*"How much do I snore?"* and *"Do my lifestyle and health numbers put me at risk of a sleep disorder?"*
SleepSense answers both with a phone recording and a short form. It then gives a clear
**"see a doctor / improve these habits"** recommendation, so that full sleep studies go to the people who need them most.

## 2. Target audience

| User | Benefit |
|---|---|
| **Adults who snore and their bed partners** | An objective snoring measurement (% of time, episodes per minute) instead of guessing |
| **High-risk groups found in our data**: overweight/obese people, people with blood pressure ≥ 130/80, short sleepers (< 7 h), high-stress jobs (sales, nursing) | Early warning and a personal action plan |
| **Shift workers and wellness-app users** | A daily sleep-habit tracker plus snoring monitoring |
| **GPs, sleep clinics and workplace health programmes** | A low-cost **pre-screening** step that prioritises who is referred for a full sleep study |

## 3. Data collection

Two public datasets from **Kaggle**:

| # | Dataset | Size | Content | Used for |
|---|---|---|---|---|
| 1 | [**Sleep Health and Lifestyle Dataset**](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset) (Laksika Tharmalingam) | 374 rows × 13 columns | Gender, age, occupation, sleep duration, sleep quality, physical activity, stress, BMI category, blood pressure, heart rate, daily steps, **sleep disorder** (None / Insomnia / Sleep Apnea) | Dashboard, statistics, disorder-risk neural network |
| 2 | [**Snoring Dataset**](https://www.kaggle.com/datasets/tareqkhanemu/snoring) (Tareq Khan) | 1,000 WAV clips, 1 s each, ~142 MB | Folder `1` = 500 snoring sounds (children, men, women, some with background noise). Folder `0` = 500 non-snoring background sounds in 10 categories of 50 (e.g. baby crying, clock ticking, door sounds) | Audio analysis, snore-detection neural network |

**How the data is collected:**

* `data/download_data.py` downloads both datasets with the **official Kaggle API (`kagglehub`)**. If Kaggle can't be
  reached, it falls back to public GitHub copies of the same Kaggle files. The data is **already included** in `data/raw/`.
* **In the app**, users add their own data: they **upload or record audio** (microphone), **upload images and videos**,
  and fill in a **lifestyle form**. This is the real-world collection path for the product.

## 4. Data analysis

All analysis code is in `src/`. `train.py` runs the whole pipeline, and `notebooks/SleepSense_Analysis.ipynb` walks
through it step by step with outputs.

### 4.1 Lifestyle data: cleaning & transformation (Lecture 1, knowledge-discovery process)

| Step | What we found | What we did |
|---|---|---|
| Data cleaning | `Sleep Disorder` empty for 219 people | Empty means *no disorder*, so we filled it with `"None"` |
| Data cleaning | Two BMI labels mean the same thing: `Normal` (195) and `Normal Weight` (21) | Merged them into `Normal` |
| Transformation | `Blood Pressure` stored as text (`"126/83"`) | Split it into numeric `Systolic BP` and `Diastolic BP` |
| Feature engineering | — | `BMI_Level` (0/1/2), `Gender_Male`, `Has Disorder`, `Short sleeper (<7 h)`, `Hypertension (≥130/80)`, `Age Group` |
| Data quality check | 242 rows repeat another row except for the ID | Noted as a limitation. The Kaggle data is partly synthetic |

**Techniques:** descriptive statistics by group, cross-tabulation, Pearson correlation, and permutation feature importance.

**Before vs after cleaning:**

| Column | Raw value | Cleaned value(s) |
|---|---|---|
| `Sleep Disorder` | *(empty)* | `None` |
| `BMI Category` | `Normal Weight` | `Normal` → `BMI_Level = 0` |
| `Blood Pressure` | `"126/83"` (text) | `Systolic BP = 126`, `Diastolic BP = 83`, `Hypertension = 1` |
| `Gender` | `Male` | `Gender_Male = 1` |

**Average profile of each group** (what the model learns to separate):

| Group | Age | Sleep (h) | Quality /10 | Stress /10 | Activity (min) | Heart rate | Daily steps | Blood pressure |
|---|---|---|---|---|---|---|---|---|
| 🔵 None (219) | 39.0 | **7.36** | **7.63** | 5.1 | 58 | 69 | 6,853 | 124 / 81 |
| 🟠 Insomnia (77) | 43.5 | **6.59** | 6.53 | 5.9 | **47** | 70 | **5,901** | 132 / 87 |
| 🟢 Sleep Apnea (78) | **49.7** | 7.03 | 7.21 | 5.7 | 75 | **73** | 7,619 | **138 / 93** |

![Correlation heatmap](reports/figures/05_correlation_heatmap.png)

### 4.2 Audio analysis (Lectures 6 & 7)

1. **Digitisation check (Lecture 6):** the raw clips use mixed formats: **44.1 kHz (508 files) and 48 kHz (492)**,
   **mono (452) and stereo (548)**, all 16-bit. We convert every clip to **mono at 16 kHz** (the usual
   microphone rate) and peak-normalise it. File size = sampling rate × bit depth × channels × duration ÷ 8.
2. **Time-domain features:** RMS / short-time energy and zero-crossing rate (ZCR).
3. **Frequency-domain features:** FFT spectrum, STFT spectrogram, Mel spectrogram, **20 MFCCs**,
   spectral centroid, bandwidth, roll-off, and **band-energy ratio** (energy below 1 kHz ÷ energy above 1 kHz).
4. Each clip becomes a **49-number feature vector** (the mean and standard deviation of each feature).

![Audio pipeline](reports/figures/14_audio_pipeline.png)

| Feature | What it measures | Lecture idea |
|---|---|---|
| **RMS energy** | How loud each frame is | Amplitude / short-time energy |
| **Zero-crossing rate** | How often the wave crosses 0 (high = noisy, high-pitched) | Time domain |
| **Spectral centroid** | The "centre of mass" of the spectrum (brightness) | Fourier transform |
| **Roll-off / bandwidth** | Where 85 % of the energy lies, and how spread out it is | Spectrum |
| **Band-energy ratio** | Energy below 1 kHz ÷ energy above it | BER |
| **MFCC 1-20** | Spectrum shape on the human-hearing (Mel) scale | MFCC / Mel spectrogram |

Below, a snore (left) is compared with a non-snore sound (right) in four views: waveform, FFT spectrum, spectrogram and MFCCs:

![Snore vs non-snore](reports/figures/09_audio_snore_vs_non.png)

**What the audio shows:** snores are low-pitched sounds. Compared with other bedroom sounds, they have a
**lower zero-crossing rate** (0.108 vs 0.151), a **lower spectral centroid** (1,657 Hz vs 1,885 Hz), and
much more energy below 1 kHz (log band-energy ratio **1.10 vs 0.29**).

![Feature distributions](reports/figures/10_audio_feature_distributions.png)

### 4.3 Neural networks built from scratch in NumPy (Lecture 2)

`src/nn_numpy.py` extends the lecture notebook (`neural_network.ipynb`). It keeps the same steps:
*initialise → forward propagation → loss → backpropagation → update*. On top of that it adds
any layer size, a softmax output for 3 classes, mini-batch training, L2 regularisation, and save/load.

> 💡 **Why the lecture XOR example failed:** it predicted `[0 0 1 0]` because it used only **2 hidden neurons** with weights
> initialised as `random × 0.01`. Those tiny weights leave the ReLU network stuck in a bad local minimum (loss ≈ 0.48).
> With **He initialisation** (`× sqrt(2/n)`) and 8 hidden neurons, the same code learns XOR: `[0 1 1 0]`.

![Neural network](reports/figures/16_neural_network.png)

| Model | Architecture | Data split | Result (held-out test set) | Baseline |
|---|---|---|---|---|
| **Snore detector** | 49 audio features → 32 ReLU → 1 sigmoid | 800 train / 200 test clips | **98.5 % accuracy**, sensitivity 99 %, specificity 98 % | Logistic regression: 91.0 % |
| **Disorder-risk model** | 11 lifestyle features → 16 ReLU → 3 softmax | 280 train / 94 test people | **90.4 % accuracy**, macro-F1 0.88 | Majority class: 58.5 %, logistic regression: 90.4 % |

| Snore detector: learning curve | Snore detector: confusion matrix |
|---|---|
| ![](reports/figures/12_snore_learning_curve.png) | ![](reports/figures/11_snore_confusion.png) |

The snore detector made only **3 mistakes out of 200** test clips (2 false alarms, 1 missed snore).

| Disorder model: loss & feature importance | Disorder model: confusion matrix |
|---|---|
| ![](reports/figures/07_disorder_model.png) | ![](reports/figures/08_disorder_confusion.png) |

The most important inputs for the disorder model are **sleep duration, systolic BP, daily steps and age**: shuffling one of them costs
the model 12-19 accuracy points.

### 4.4 Image processing: the spectrogram as a grey-level image (Lectures 3–5, OpenCV)

A night recording becomes a spectrogram, and the 0–1 kHz band is treated as a **grey image**
(sampling/quantisation: dB values are mapped to 0–255). The image is then processed as follows:

`Gaussian blur 5×5` → `Otsu threshold (histogram-dependent technique, T = 102)` → `morphological open/close`
→ column activity profile → **sound events**. Sobel, Prewitt (kernels built with NumPy and applied with `filter2D`) and
Canny show the event edges.

![Image pipeline](reports/figures/15_image_pipeline.png)

![Spectrogram image processing](reports/figures/13_spectrogram_image_processing.png)

*From top to bottom: the grey image → blur → Otsu mask → Sobel → Prewitt → Canny → detected events. In the bottom panel, the shading is the
ground truth (orange = snore, blue = other sound) and the blue line rises exactly where the sounds are.*

| Event | Found by image segmentation (s) | P(snore) from NN | Prediction | Truth |
|---|---|---|---|---|
| 1 | 1.81 – 2.69 | 1.00 | 😴 snore | snore ✅ |
| 2 | 4.78 – 5.84 | 0.00 | 🔈 other | other ✅ |
| 3 | 7.50 – 8.53 | 1.00 | 😴 snore | snore ✅ |
| 4 | 10.59 – 11.65 | 0.995 | 😴 snore | snore ✅ |
| 5 | 13.62 – 14.66 | 0.00 | 🔈 other | other ✅ |
| 6 | 15.86 – 16.91 | 0.998 | 😴 snore | snore ✅ |
| 7 | 18.88 – 19.81 | 0.00 | 🔈 other | other ✅ |
| 8 | 22.21 – 23.02 | 1.00 | 😴 snore | snore ✅ |
| 9 | 24.61 – 25.57 | 0.999 | 😴 snore | snore ✅ |

This gives a **two-stage pipeline**: *image segmentation finds where the sounds are*, and *the audio neural network
decides whether each one is a snore*. On a 27-second test night made from 9 real dataset clips (6 snores and 3 other sounds,
separated by quiet room noise), **all 9 events were found and all 9 were classified correctly**.

### 4.5 Video: sleep-motion detection (Lecture 5, image subtraction)

`grey → Gaussian blur → |frame(t) − frame(t−1)| → threshold → dilate → contours`. The result is a motion timeline, a list of
movement episodes, and the % of time spent moving (a measure of restless sleep). On the demo clip it found both turn-overs at
**5.2–6.8 s** and **13.2–14.2 s**. *The demo clip is a synthetic test video generated by `train.py`. Users can upload
their own night-camera video.*

![Motion monitor](reports/screenshots/app_motion_monitor.png)

## 5. Data visualization

13 charts and 4 diagrams are saved in `reports/figures/`, and the app shows **interactive Plotly charts** (hover, filters) for the same views.
All charts use one colour-blind-checked palette (blue = None, orange = Insomnia/snore, green = Sleep Apnea).

| Question | Chart | Why this chart |
|---|---|---|
| How common is each disorder? | Horizontal bar chart | Compares the size of 3 categories |
| Does sleep length relate to quality? | Scatter plot coloured by disorder | Shows the relationship between two numeric variables |
| Does stress affect quality? | Box plot per stress level | Shows the distribution, not only the mean |
| Does weight matter? | 100 % stacked bar chart (BMI × disorder) | Shows shares inside each group |
| What relates to what? | Correlation heatmap | Shows all variable pairs at once |
| Which jobs are at risk? | Ranked bar chart (with *n*) | Ranks the jobs and shows each group size |
| What does a snore look like? | Waveform, FFT, spectrogram and MFCC panels | Shows the time, frequency and time-frequency views side by side |
| Which features separate snores? | Overlaid histograms | Shows how much the two classes overlap |
| How good are the models? | Learning curves and confusion matrices | Shows training progress and error types |
| When did the person snore or move? | Probability-per-window timeline and motion timeline | Turns a night into events you can act on |

| How common is each disorder? | Does weight matter? |
|---|---|
| ![](reports/figures/01_disorder_distribution.png) | ![](reports/figures/04_bmi_vs_disorder.png) |
| **Does sleep length relate to quality?** | **Does stress affect quality?** |
| ![](reports/figures/02_duration_vs_quality.png) | ![](reports/figures/03_stress_vs_quality.png) |

![Occupation](reports/figures/06_occupation_disorder_rate.png)

### Key findings
* **Weight is the strongest risk factor:** BMI level correlates **r = 0.79** with having a disorder.
  **87 %** of overweight people and **100 %** of obese people have a disorder, compared with **7 %** of normal-weight people.
* **Blood pressure:** **46 %** of people with BP ≥ 130/80 have a disorder, compared with **5 %** of people below it.
* **Sleep duration drives quality** (r = 0.88). Short sleepers (< 7 h) rate their quality **6.1 vs 8.2**.
* **Stress damages sleep quality** (r = −0.90).
* **Riskiest occupations:** salespeople (94 % have a disorder, 6.4 h of sleep, stress 7/10) and nurses (88 %).
  Engineers have the lowest rates (10 %, 8.0 h of sleep, stress 3.9).
* **Apnea vs insomnia profile:** people with sleep apnea are older (49.7 yrs) and have the highest blood pressure (138/93).
  People with insomnia sleep the least (6.6 h) and have the lowest activity levels.

## 6. Actionable outcomes

The analysis leads directly to these features and decisions in the app:

| Finding | Feature / action in SleepSense |
|---|---|
| Snores can be told apart from other sounds with 98.5 % accuracy | **Snore Detector**: upload or record a night and get the % of time snoring, the number of episodes, and a red/orange/green flag |
| Frequent snoring + BMI ≥ 25 or BP ≥ 130 are the main apnea warning signs | **Referral rule**: *"Talk to a doctor about a sleep study"* when snoring ≥ 30 % and one of those signs is present, or when the model gives apnea or insomnia > 50 % |
| BMI, blood pressure and sleep duration are the top predictors | **Risk Check** form → neural-network probabilities + a **personal action plan** (e.g. a 7+ h sleep schedule, weight-loss advice, a BP check) |
| Stress has the strongest link to poor quality (r = −0.90) | Wind-down / stress-reduction tip when stress ≥ 7 |
| Sales and nursing staff have ~90 % disorder rates | Recommendation: **workplace screening programmes** for high-risk occupations (shift work, high stress) |
| Restless movement is visible on video | **Motion Monitor**: movement episodes per night as a sleep-quality signal |
| A single night is not enough | Advice to record several nights and re-check in 2–4 weeks; trend tracking is on the roadmap |

## 7. The application

A Streamlit web app with 6 pages:

```
 Sidebar                         Main area
┌──────────────────────┐  ┌────────────────────────────────────────────┐
│ 🌙 SleepSense         │  │  🏠 Overview        problem + scores        │
│  ○ Overview          │  │  📊 Dashboard       filters → KPIs → charts │
│  ○ Dashboard         │  │  🎙️ Snore Detector  audio → NN → report     │
│  ○ Snore Detector    │──▶  🖼️ Image Lab       8 tabs of techniques    │
│  ○ Image Lab         │  │  🎥 Motion Monitor  video → movement        │
│  ○ Motion Monitor    │  │  🩺 Risk Check      form → NN → action plan │
│  ○ Risk Check        │  └────────────────────────────────────────────┘
└──────────────────────┘
```

| Page | What it does |
|---|---|
| 🏠 **Overview** | Problem, solution, audience, model scores, data sources |
| 📊 **Sleep Data Dashboard** | Filters (gender, age, occupation), KPI tiles, 6 interactive charts, key findings, data table with CSV download |
| 🎙️ **Snore Detector** | Upload a WAV / **record with the microphone** / use a demo → digital-audio properties (sampling rate, bit depth, bit rate, size), snore probability per 1-s window, waveform, FFT, spectrogram, MFCCs, ZCR/RMS/centroid, and spectrogram-image segmentation |
| 🖼️ **Image Lab** | Every image technique from the course on any uploaded image: sampling & quantisation, RGB channels, histogram equalisation, Gaussian/median blur, global/mean/P-tile/Otsu/adaptive/double thresholding, K-means, region growing, Sobel/Prewitt/Laplacian/Canny, image algebra (add, subtract, AND, NOT), JPEG vs PNG compression ratio and PSNR |
| 🎥 **Sleep Motion Monitor** | Upload a video → frame-difference motion timeline, movement episodes, difference images and masks |
| 🩺 **My Sleep Risk Check** | Lifestyle form (the snoring % is filled in automatically from the Snore Detector) → NumPy NN risk probabilities, referral flag, action plan |

### Screenshots

**🏠 Overview**
![](reports/screenshots/app_overview.png)

**📊 Sleep Data Dashboard** (interactive Plotly charts with gender / age / occupation filters)
![](reports/screenshots/app_dashboard.png)

**🎙️ Snore Detector**: audio properties, then the snore probability for each 1-second window
![](reports/screenshots/app_snore_detector.png)

**🎙️ Snore Detector**: spectrogram, MFCCs and frame features
![](reports/screenshots/app_snore_analysis.png)

**🎙️ Snore Detector**: the spectrogram treated as an image, and the segmented sound events
![](reports/screenshots/app_snore_segmentation.png)

**🖼️ Image Lab**: the Thresholding tab (global, mean, P-tile, Otsu, adaptive, double)
![](reports/screenshots/app_image_lab.png)

**🎥 Sleep Motion Monitor**: movement timeline from frame subtraction
![](reports/screenshots/app_motion_monitor.png)

**🩺 My Sleep Risk Check**: model probabilities and a personal action plan
![](reports/screenshots/app_risk_check.png)

## 8. How to run it

Requires **Python 3.10+**. In a terminal opened in the project folder:

```bash
# 1) install the libraries
pip install -r requirements.txt

# 2) (optional) re-download the Kaggle data. It is already in data/raw/
python data/download_data.py

# 3) (optional) re-run the full analysis: cleaning, features, training, figures, metrics
python train.py

# 4) start the web app → opens http://localhost:8501
streamlit run app/app.py
```

To view the step-by-step analysis, run `jupyter notebook notebooks/SleepSense_Analysis.ipynb`.

## 9. Project structure

```
SleepSense/
├── README.md                    ← this file
├── requirements.txt
├── train.py                     ← full pipeline: analysis → models → figures → metrics.json
├── app/
│   └── app.py                   ← Streamlit web application (6 pages)
├── src/
│   ├── nn_numpy.py              ← neural network from scratch (extends the lecture notebook)
│   ├── audio_processing.py      ← sampling, FFT, STFT, Mel, MFCC, ZCR, RMS, BER, features
│   ├── image_processing.py      ← OpenCV: thresholds, segmentation, edges, compression, motion
│   └── sleep_analysis.py        ← cleaning + statistics for the lifestyle data
├── data/
│   ├── download_data.py         ← Kaggle download (kagglehub, with mirror fallback)
│   ├── raw/                     ← Sleep_health_and_lifestyle_dataset.csv, snoring/0, snoring/1
│   └── processed/               ← sleep_clean.csv, audio_features.csv
├── models/                      ← snore_nn.npz, disorder_nn.npz (trained weights + scalers)
├── notebooks/
│   └── SleepSense_Analysis.ipynb ← executed walkthrough
├── reports/
│   ├── metrics.json             ← every number in this README
│   ├── make_diagrams.py         ← draws the architecture / pipeline / network diagrams
│   ├── figures/                 ← 13 charts + 4 diagrams (PNG)
│   └── screenshots/             ← screenshots of every app page
└── assets/demo/                 ← demo night recording, sample clips, synthetic motion video
```

## 10. Requirements checklist

| Exam requirement | Where |
|---|---|
| ✅ Healthcare / personal-wellness problem | Sleep apnea & insomnia screening, §1 |
| ✅ Problem statement | §1 |
| ✅ Target audience | §2 |
| ✅ Data collection (methods & sources) | §3: two Kaggle datasets + in-app upload/recording, `data/download_data.py` |
| ✅ Data analysis (approach, techniques, tools) | §4: cleaning, statistics, audio features, NumPy NNs, image processing, video motion |
| ✅ Data visualization | §5: 13 figures + interactive dashboard |
| ✅ Actionable outcomes | §6: Snore Detector flags, referral rule, action plan, screening programmes |
| ✅ Uses multimedia tools from the lectures | Audio (L6–7), image (L3–5 + OpenCV sections), video (L5), NN (L2), data (L1) |
| ✅ A working application | `streamlit run app/app.py` (all 6 pages tested) |

## 11. Limitations & future work

* **Screening, not diagnosis.** Only a sleep study can diagnose apnea. SleepSense decides *who should get one*.
* **The lifestyle dataset is partly synthetic** (it has many near-duplicate rows), so the 90 % accuracy is optimistic.
  The model should be re-trained on clinical data.
* The snoring clips come from online sound libraries. Real bedroom recordings are noisier, so more data from real
  phones is needed. The demo night is built from dataset clips, some of which were in the training set.
  The 98.5 % figure comes from the separate held-out test set.
* **Future work:** a mobile app that records all night, a CNN on Mel-spectrogram images, an apnea-pause detector
  (silence after a snore), multi-night trend charts, and wearable heart-rate / SpO₂ input.

---
*Data: Kaggle, "Sleep Health and Lifestyle Dataset" (uom190346a) and "Snoring" (tareqkhanemu).
For education only.*
