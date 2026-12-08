# SleepSense

Sleep and snoring health monitor. Final project for Advanced Multimedia (Dr. Wessam Samir), 12th exam.

**Exam question:** Using multimedia tools, design and develop an application aimed at solving a specific problem or
enhancing the accuracy and efficiency of existing solutions within the healthcare and personal wellness sector.

SleepSense is a web application built with Python and Streamlit. It checks people at home for snoring and for
signs of a sleep disorder (sleep apnea or insomnia). It works with data, audio, images and video:

| Media | What we do with it | Lectures |
|---|---|---|
| Data | Clean and analyse 374 lifestyle records, then predict disorder risk with a neural network | 1, 2 |
| Audio | Detect snoring in a night recording (sampling, FFT, spectrogram, MFCC, ZCR, energy) | 6, 7 |
| Image | Treat the spectrogram as an image and segment the sound events (blur, Otsu, Sobel, Prewitt, Canny). The Image Lab page shows the rest of the image techniques | 3, 4, 5, OpenCV sections |
| Video | Detect body movement during sleep using frame subtraction | 5 |

![System architecture](reports/figures/00_system_architecture.png)

| Snore Detector page | Dashboard page |
|---|---|
| ![](reports/screenshots/app_snore_detector.png) | ![](reports/screenshots/app_dashboard.png) |

Main results:

| Snore detector | Disorder-risk model | Event segmentation | Data used |
|:---:|:---:|:---:|:---:|
| 98.5% accuracy<br>99% sensitivity, 98% specificity | 90.4% accuracy<br>(baseline 58.5%) | 9 of 9 sound events found<br>and classified correctly | 374 people<br>1,000 audio clips |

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
11. [Limitations and future work](#11-limitations-and-future-work)

## 1. Problem statement

Sleep disorders are common and most people who have one are never diagnosed.

- Obstructive sleep apnea (OSA): the airway keeps closing during sleep. If it is not treated it is linked to high
  blood pressure, heart disease, stroke, diabetes and accidents caused by daytime sleepiness.
- Insomnia: trouble falling or staying asleep. It is linked to stress, depression and lower productivity.

The standard test is polysomnography, a full night in a sleep lab. It is expensive, the waiting lists are long, it
needs specialist staff, and it only records one night in a bed the patient is not used to. Because of this, many
people at risk never get tested.

Loud and regular snoring is the most common early sign of sleep apnea, but the person who snores usually has no idea
how often it happens.

So the problem is that there is no cheap way to answer two questions at home: "How much do I snore?" and "Do my
lifestyle and health numbers put me at risk of a sleep disorder?" SleepSense answers both from a phone recording and a
short form, then tells the user either to see a doctor or which habits to improve. The goal is that full sleep studies
go to the people who need them most.

## 2. Target audience

| User | What they get |
|---|---|
| Adults who snore, and their partners | A real measurement of snoring (% of the night, episodes per minute) instead of guessing |
| High-risk groups we found in the data: overweight or obese people, blood pressure of 130/80 or more, people sleeping under 7 hours, high-stress jobs (sales, nursing) | Early warning and a personal action plan |
| Shift workers and people who use wellness apps | Tracking of sleep habits and snoring |
| GPs, sleep clinics and workplace health programmes | A cheap first screening step to decide who should be sent for a full sleep study |

## 3. Data collection

We used two public datasets from Kaggle:

| # | Dataset | Size | Content | Used for |
|---|---|---|---|---|
| 1 | [Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset) (Laksika Tharmalingam) | 374 rows, 13 columns | Gender, age, occupation, sleep duration, sleep quality, physical activity, stress, BMI category, blood pressure, heart rate, daily steps, sleep disorder (None / Insomnia / Sleep Apnea) | Dashboard, statistics, disorder-risk model |
| 2 | [Snoring Dataset](https://www.kaggle.com/datasets/tareqkhanemu/snoring) (Tareq Khan) | 1,000 WAV clips of 1 s, about 142 MB | Folder `1`: 500 snoring sounds (children, men, women, some with background noise). Folder `0`: 500 other sounds, 10 categories of 50 (for example baby crying, clock ticking, door sounds) | Audio analysis, snore-detection model |

How the data is collected:

- `data/download_data.py` downloads both datasets using the Kaggle API (`kagglehub`). If Kaggle can't be reached it
  uses public GitHub copies of the same files. The data is already in `data/raw/`, so this step is optional.
- Inside the app, users add their own data: they upload or record audio with the microphone, upload images and
  videos, and fill in a lifestyle form.

## 4. Data analysis

The analysis code is in `src/`. `train.py` runs everything, and `notebooks/SleepSense_Analysis.ipynb` goes through
it step by step with the outputs.

### 4.1 Lifestyle data: cleaning and transformation

We followed the knowledge discovery steps from Lecture 1.

| Step | Problem found | What we did |
|---|---|---|
| Cleaning | `Sleep Disorder` is empty for 219 people | Empty means no disorder, so we filled it with `None` |
| Cleaning | `Normal` (195) and `Normal Weight` (21) are the same BMI group | Merged into `Normal` |
| Transformation | `Blood Pressure` is text, like `126/83` | Split into `Systolic BP` and `Diastolic BP` |
| New features | | `BMI_Level` (0/1/2), `Gender_Male`, `Has Disorder`, `Short sleeper (<7 h)`, `Hypertension (>=130/80)`, `Age Group` |
| Quality check | 242 rows are the same as another row apart from the ID | Kept, but listed as a limitation (the dataset is partly synthetic) |

Example of one row before and after cleaning:

| Column | Raw value | After cleaning |
|---|---|---|
| `Sleep Disorder` | (empty) | `None` |
| `BMI Category` | `Normal Weight` | `Normal`, `BMI_Level = 0` |
| `Blood Pressure` | `"126/83"` | `Systolic BP = 126`, `Diastolic BP = 83`, `Hypertension = 1` |
| `Gender` | `Male` | `Gender_Male = 1` |

Techniques used: group averages, cross tabulation, Pearson correlation and permutation feature importance.

Average values for each group:

| Group | Age | Sleep (h) | Quality /10 | Stress /10 | Activity (min) | Heart rate | Daily steps | Blood pressure |
|---|---|---|---|---|---|---|---|---|
| None (219) | 39.0 | 7.36 | 7.63 | 5.1 | 58 | 69 | 6,853 | 124/81 |
| Insomnia (77) | 43.5 | 6.59 | 6.53 | 5.9 | 47 | 70 | 5,901 | 132/87 |
| Sleep Apnea (78) | 49.7 | 7.03 | 7.21 | 5.7 | 75 | 73 | 7,619 | 138/93 |

![Correlation heatmap](reports/figures/05_correlation_heatmap.png)

### 4.2 Audio analysis (Lectures 6 and 7)

1. Digitisation check: the clips are not all recorded the same way. 508 are 44.1 kHz and 492 are 48 kHz,
   452 are mono and 548 are stereo, and all are 16-bit. We convert every clip to mono, resample it to 16 kHz and
   normalise it. File size = sampling rate x bit depth x channels x duration / 8.
2. Time-domain features: RMS (short-time energy) and zero-crossing rate.
3. Frequency-domain features: FFT, STFT spectrogram, Mel spectrogram, 20 MFCCs, spectral centroid, bandwidth,
   roll-off and band energy ratio (energy under 1 kHz divided by energy above 1 kHz).
4. For each clip we take the mean and standard deviation of these features, which gives 49 numbers per clip.

![Audio pipeline](reports/figures/14_audio_pipeline.png)

| Feature | What it measures |
|---|---|
| RMS energy | How loud each frame is |
| Zero-crossing rate | How often the signal crosses zero (higher for noisy or high-pitched sounds) |
| Spectral centroid | Where the "centre" of the spectrum is (brightness of the sound) |
| Roll-off and bandwidth | The frequency under which 85% of the energy lies, and how spread out the spectrum is |
| Band energy ratio | Low-frequency energy compared with high-frequency energy |
| MFCC 1 to 20 | Shape of the spectrum on the Mel scale (close to how we hear) |

A snore clip (left) and a non-snore clip (right): waveform, FFT, spectrogram and MFCCs.

![Snore vs non-snore](reports/figures/09_audio_snore_vs_non.png)

Snores are low-pitched. Compared with the other sounds they have a lower zero-crossing rate (0.108 vs 0.151), a lower
spectral centroid (1,657 Hz vs 1,885 Hz), and a lot more of their energy under 1 kHz (log band energy ratio 1.10 vs 0.29).

![Feature distributions](reports/figures/10_audio_feature_distributions.png)

### 4.3 Neural networks in NumPy (Lecture 2)

`src/nn_numpy.py` is based on the lecture notebook (`neural_network.ipynb`) and keeps the same steps: initialise,
forward propagation, loss, backpropagation, update. We added support for any layer size, a softmax output for 3
classes, mini-batch training, L2 regularisation and saving/loading the weights.

Note on the lecture XOR example: it printed `[0 0 1 0]` instead of `[0 1 1 0]`. It only has 2 hidden neurons and
starts the weights at `random * 0.01`, and with weights that small the ReLU network gets stuck (the loss stays around
0.48). With He initialisation (`random * sqrt(2/n)`) and 8 hidden neurons the same code learns XOR correctly.

![Neural network](reports/figures/16_neural_network.png)

| Model | Layers | Train / test | Test result | Baseline |
|---|---|---|---|---|
| Snore detector | 49 inputs, 32 ReLU, 1 sigmoid | 800 / 200 clips | 98.5% accuracy, 99% sensitivity, 98% specificity | Logistic regression 91.0% |
| Disorder-risk model | 11 inputs, 16 ReLU, 3 softmax | 280 / 94 people | 90.4% accuracy, macro F1 0.88 | Most common class 58.5%, logistic regression 90.4% |

| Snore detector learning curve | Snore detector confusion matrix |
|---|---|
| ![](reports/figures/12_snore_learning_curve.png) | ![](reports/figures/11_snore_confusion.png) |

The snore detector got 3 of the 200 test clips wrong (2 false alarms and 1 missed snore).

| Disorder model loss and feature importance | Disorder model confusion matrix |
|---|---|
| ![](reports/figures/07_disorder_model.png) | ![](reports/figures/08_disorder_confusion.png) |

For the disorder model the most important inputs are sleep duration, systolic blood pressure, daily steps and age.
Shuffling any one of them lowers the accuracy by 12 to 19 points.

### 4.4 Image processing on the spectrogram (Lectures 3 to 5, OpenCV sections)

We take the spectrogram of a night recording, keep the 0 to 1 kHz band, and map the dB values to grey levels 0 to 255
so it becomes a normal grey image. Then:

![Image pipeline](reports/figures/15_image_pipeline.png)

Sobel, Prewitt (kernels written in NumPy and applied with `filter2D`) and Canny are also shown to see the event edges.

![Spectrogram image processing](reports/figures/13_spectrogram_image_processing.png)

From top to bottom: grey image, blur, Otsu mask, Sobel, Prewitt, Canny, detected events. In the last panel the coloured
areas are the real labels (orange for snore, blue for other sounds) and the blue line is what the image processing found.

The image processing finds where the sounds are, then the snore neural network decides whether each sound is a snore.
We tested this on a 27-second recording made from 9 dataset clips (6 snores, 3 other sounds) with quiet room noise in
between:

| Event | Found at (s) | P(snore) | Predicted | Actual |
|---|---|---|---|---|
| 1 | 1.81 - 2.69 | 1.00 | snore | snore |
| 2 | 4.78 - 5.84 | 0.00 | other | other |
| 3 | 7.50 - 8.53 | 1.00 | snore | snore |
| 4 | 10.59 - 11.65 | 0.995 | snore | snore |
| 5 | 13.62 - 14.66 | 0.00 | other | other |
| 6 | 15.86 - 16.91 | 0.998 | snore | snore |
| 7 | 18.88 - 19.81 | 0.00 | other | other |
| 8 | 22.21 - 23.02 | 1.00 | snore | snore |
| 9 | 24.61 - 25.57 | 0.999 | snore | snore |

All 9 events were found and all 9 were classified correctly.

### 4.5 Video: movement detection (Lecture 5, image subtraction)

Steps: convert to grey, Gaussian blur, subtract the previous frame (`|frame(t) - frame(t-1)|`), threshold, dilate,
find contours. This gives a timeline of movement, a list of movement episodes and the percentage of time spent moving,
which is a sign of restless sleep. On the demo clip it found both turns, at 5.2 to 6.8 s and 13.2 to 14.2 s.
The demo clip is a synthetic test video made by `train.py`; users can upload their own video.

![Motion monitor](reports/screenshots/app_motion_monitor.png)

## 5. Data visualization

`reports/figures/` has 13 charts and 4 diagrams. The app shows the same views as interactive Plotly charts with
filters. All charts use the same colours: blue for None, orange for Insomnia (and snoring), green for Sleep Apnea.

| Question | Chart type |
|---|---|
| How common is each disorder? | Horizontal bar chart |
| Is sleep length related to quality? | Scatter plot coloured by disorder |
| Does stress affect quality? | Box plot for each stress level |
| Does weight matter? | 100% stacked bar chart |
| Which variables are related? | Correlation heatmap |
| Which jobs have the most disorders? | Sorted bar chart with group sizes |
| What does a snore look like? | Waveform, FFT, spectrogram and MFCC plots |
| Which audio features separate snores? | Overlapping histograms |
| How good are the models? | Learning curves and confusion matrices |
| When did the person snore or move? | Probability per window and movement timeline |

| Disorder distribution | BMI and disorder |
|---|---|
| ![](reports/figures/01_disorder_distribution.png) | ![](reports/figures/04_bmi_vs_disorder.png) |
| Sleep duration and quality | Stress and quality |
| ![](reports/figures/02_duration_vs_quality.png) | ![](reports/figures/03_stress_vs_quality.png) |

![Occupation](reports/figures/06_occupation_disorder_rate.png)

### Findings
- Weight has the strongest link: BMI level and having a disorder have a correlation of 0.79. 87% of overweight people
  and all obese people in the data have a disorder, compared with 7% of normal-weight people.
- Blood pressure: 46% of people with 130/80 or higher have a disorder, compared with 5% below that.
- Sleep duration and quality are strongly related (r = 0.88). People sleeping under 7 hours rate their sleep 6.1 on
  average, others 8.2.
- Stress has the strongest negative link with quality (r = -0.90).
- Salespeople (94% with a disorder, 6.4 h sleep, stress 7) and nurses (88%) are the worst groups. Engineers are the
  best (10%, 8.0 h sleep, stress 3.9).
- People with sleep apnea are older on average (49.7) and have the highest blood pressure (138/93). People with
  insomnia sleep the least (6.6 h) and are the least active.

## 6. Actionable outcomes

| Finding | What the app does with it |
|---|---|
| Snores can be separated from other sounds with 98.5% accuracy | Snore Detector: upload or record a night, get the % of time snoring, number of episodes and a red, orange or green result |
| Frequent snoring together with BMI of 25+ or blood pressure of 130+ is the main warning sign of apnea | The app tells the user to see a doctor about a sleep study when snoring is 30% or more and one of these is true, or when the model gives apnea or insomnia over 50% |
| BMI, blood pressure and sleep duration are the strongest predictors | Risk Check: model probabilities plus a personal action plan (sleep schedule, weight, blood pressure check) |
| Stress has the strongest link with poor sleep quality | Stress-reduction advice when stress is 7 or more |
| Sales and nursing staff have disorder rates around 90% | Suggestion of workplace screening for high-risk jobs |
| Movement can be seen on video | Motion Monitor: movement episodes per night |
| One night is not enough | Users are told to record several nights and check again after 2 to 4 weeks |

## 7. The application

The app is made with Streamlit and has 6 pages, chosen from the sidebar:

| Page | What it does |
|---|---|
| Overview | Problem, solution, users, model results, data sources |
| Sleep Data Dashboard | Filters (gender, age, occupation), summary numbers, 6 interactive charts, findings, data table and CSV download |
| Snore Detector | Upload a WAV, record with the microphone or use a demo. Shows the audio properties (sampling rate, bit depth, bit rate, size), snore probability for each 1-second window, waveform, FFT, spectrogram, MFCCs, ZCR, RMS, centroid and the spectrogram image segmentation |
| Image Lab | The image techniques from the course on any uploaded image: sampling and quantisation, RGB channels, histogram equalisation, Gaussian and median blur, global / mean / P-tile / Otsu / adaptive / double thresholding, K-means, region growing, Sobel, Prewitt, Laplacian, Canny, image arithmetic and logic (add, subtract, AND, NOT), JPEG and PNG compression ratio and PSNR |
| Sleep Motion Monitor | Upload a video and get the movement timeline, movement episodes, difference images and masks |
| My Sleep Risk Check | Lifestyle form (the snoring % comes from the Snore Detector automatically), model probabilities, doctor referral and action plan |

### Screenshots

Overview

![](reports/screenshots/app_overview.png)

Sleep Data Dashboard

![](reports/screenshots/app_dashboard.png)

Snore Detector: audio properties and snore probability for each 1-second window

![](reports/screenshots/app_snore_detector.png)

Snore Detector: spectrogram, MFCCs and frame features

![](reports/screenshots/app_snore_analysis.png)

Snore Detector: spectrogram as an image and the segmented sound events

![](reports/screenshots/app_snore_segmentation.png)

Image Lab, thresholding tab

![](reports/screenshots/app_image_lab.png)

Sleep Motion Monitor

![](reports/screenshots/app_motion_monitor.png)

My Sleep Risk Check

![](reports/screenshots/app_risk_check.png)

## 8. How to run it

You need Python 3.10 or newer. Open a terminal in the project folder and run:

```bash
# install the libraries
pip install -r requirements.txt

# optional: download the Kaggle data again (it is already in data/raw/)
python data/download_data.py

# optional: run the whole analysis again (cleaning, features, training, figures, metrics)
python train.py

# start the app, it opens at http://localhost:8501
streamlit run app/app.py
```

To see the analysis step by step, open `notebooks/SleepSense_Analysis.ipynb` in Jupyter.

## 9. Project structure

```
SleepSense/
  README.md
  requirements.txt
  train.py                      full pipeline: analysis, models, figures, metrics.json
  app/
    app.py                      Streamlit app (6 pages)
  src/
    nn_numpy.py                 neural network in NumPy (based on the lecture notebook)
    audio_processing.py         sampling, FFT, STFT, Mel, MFCC, ZCR, RMS, BER, features
    image_processing.py         OpenCV: thresholding, segmentation, edges, compression, motion
    sleep_analysis.py           cleaning and statistics for the lifestyle data
  data/
    download_data.py            Kaggle download (kagglehub, with a mirror as backup)
    raw/                        Sleep_health_and_lifestyle_dataset.csv, snoring/0, snoring/1
    processed/                  sleep_clean.csv, audio_features.csv
  models/                       snore_nn.npz, disorder_nn.npz (weights and scalers)
  notebooks/
    SleepSense_Analysis.ipynb   analysis notebook with outputs
  reports/
    metrics.json                all the numbers in this README
    make_diagrams.py            draws the architecture, pipeline and network diagrams
    figures/                    13 charts and 4 diagrams
    screenshots/                screenshots of the app
  assets/demo/                  demo night recording, sample clips, synthetic motion video
```

## 10. Requirements checklist

| Requirement | Where |
|---|---|
| Healthcare / wellness problem | Sleep apnea and insomnia screening (section 1) |
| Problem statement | Section 1 |
| Target audience | Section 2 |
| Data collection | Section 3, `data/download_data.py`, upload and recording in the app |
| Data analysis | Section 4 |
| Data visualization | Section 5 and the dashboard page |
| Actionable outcomes | Section 6 |
| Multimedia tools from the lectures | Audio (L6, L7), image (L3 to L5, OpenCV sections), video (L5), neural networks (L2), data (L1) |
| Working application | `streamlit run app/app.py` |

## 11. Limitations and future work

- This is a screening tool and not a diagnosis. Only a sleep study can diagnose apnea; the app helps decide who
  should do one.
- The lifestyle dataset is partly synthetic (a lot of repeated rows), so the 90% accuracy is probably higher than it
  would be on real patients. The model should be trained again on clinical data.
- The snoring clips come from online sound libraries. Real bedroom recordings have more noise, so more real phone
  recordings are needed. The 27-second demo recording uses some clips that were in the training set; the 98.5% result
  comes from the separate test set.
- Future work: a mobile app that records the whole night, a CNN on Mel spectrogram images, detecting breathing pauses
  after snores, charts across several nights, and input from wearables (heart rate, SpO2).

Data: Kaggle, "Sleep Health and Lifestyle Dataset" (uom190346a) and "Snoring" (tareqkhanemu). For educational use.
