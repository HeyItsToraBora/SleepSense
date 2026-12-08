"""
Image & video processing with OpenCV (Lectures 3, 4, 5 + OpenCV sections).

Two uses inside SleepSense:
  A) "Spectrogram as an image": the snoring spectrogram is treated as a grey-level
     image and segmented with thresholding / edge detection to find snore events.
  B) Sleep-motion monitoring: image subtraction between video frames detects body
     movement during the night (Lecture 5: subtraction is used to detect motion).
"""
import cv2
import numpy as np


# ---------- fundamentals (sampling / quantisation / colour) ----------
def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def to_uint8(a):
    """Map any 2-D array (e.g. a dB spectrogram) to a 0-255 grey image."""
    a = np.asarray(a, dtype=float)
    a = (a - a.min()) / (a.max() - a.min() + 1e-12)
    return (a * 255).astype(np.uint8)


def quantize(gray, levels):
    """Reduce grey levels (quantisation), e.g. 256 -> 8 levels."""
    step = 256 // levels
    return (gray // step) * step + step // 2


def downsample(img, factor):
    """Reduce spatial sampling then scale back (shows pixelation)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def histogram(gray):
    return cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()


def equalize(gray):
    return cv2.equalizeHist(gray)


# ---------- smoothing ----------
def gaussian_blur(gray, k=5):
    k = k if k % 2 == 1 else k + 1
    return cv2.GaussianBlur(gray, (k, k), 0)


def median_blur(gray, k=5):
    k = k if k % 2 == 1 else k + 1
    return cv2.medianBlur(gray, k)


# ---------- thresholding / segmentation (Lecture 4) ----------
def threshold_global(gray, T=127):
    return cv2.threshold(gray, T, 255, cv2.THRESH_BINARY)[1]


def threshold_mean(gray):
    """Mean technique: T = average grey level."""
    T = int(gray.mean())
    return T, threshold_global(gray, T)


def threshold_ptile(gray, p=0.2):
    """P-tile technique: object is known to occupy the brightest p fraction of pixels."""
    T = int(np.percentile(gray, 100 * (1 - p)))
    return T, threshold_global(gray, T)


def threshold_otsu(gray):
    """Histogram-dependent technique (Otsu picks the valley between two peaks)."""
    T, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(T), out


def threshold_double(gray, t1, t2):
    """Double threshold: white if t1 < pixel <= t2."""
    return np.where((gray > t1) & (gray <= t2), 255, 0).astype(np.uint8)


def threshold_adaptive(gray, block=31, C=5):
    """Dynamic / adaptive threshold: T depends on (x, y)."""
    block = block if block % 2 == 1 else block + 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, C)


def kmeans_segment(img, k=3):
    """K-means clustering segmentation on pixel values."""
    data = img.reshape(-1, img.shape[2] if img.ndim == 3 else 1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    return centers.astype(np.uint8)[labels.ravel()].reshape(img.shape)


def region_grow(gray, seed, thresh=5):
    """Region growing from a seed: add 4-neighbours with |f(seed) - f(p)| <= thresh."""
    h, w = gray.shape
    seed_val = int(gray[seed])
    mask = np.zeros_like(gray, dtype=np.uint8)
    stack = [seed]
    while stack:
        y, x = stack.pop()
        if 0 <= y < h and 0 <= x < w and not mask[y, x] and abs(int(gray[y, x]) - seed_val) <= thresh:
            mask[y, x] = 255
            stack.extend([(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)])
    return mask


# ---------- gradients & edges ----------
def sobel(gray):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return to_uint8(np.hypot(gx, gy))


PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)


def prewitt(gray):
    """Prewitt kernels built with NumPy and applied with filter2D (section slides)."""
    g = gray.astype(np.float32)
    gx = cv2.filter2D(g, -1, PREWITT_X)
    gy = cv2.filter2D(g, -1, PREWITT_Y)
    return to_uint8(np.hypot(gx, gy))


def laplacian(gray):
    return to_uint8(np.abs(cv2.Laplacian(gray, cv2.CV_64F)))


def canny(gray, low=50, high=150, blur=5):
    """Canny: Gaussian smoothing -> Sobel gradient -> NMS -> double threshold + hysteresis."""
    return cv2.Canny(gaussian_blur(gray, blur), low, high)


# ---------- morphology / image algebra (Lecture 5) ----------
def clean_mask(mask, k=3):
    kernel = np.ones((k, k), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)


def subtract(a, b):
    return cv2.absdiff(a, b)


def logical_and(a, b):
    return cv2.bitwise_and(a, b)


# ---------- compression (Lecture 5) ----------
def jpeg_compress(img, quality=50):
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    dec = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    raw = img.nbytes
    return dec, {"raw_bytes": raw, "compressed_bytes": int(enc.nbytes),
                 "compression_ratio": round(raw / enc.nbytes, 2),
                 "psnr_db": round(cv2.PSNR(img, dec), 2)}


def png_compress(img):
    ok, enc = cv2.imencode(".png", img)
    return {"raw_bytes": img.nbytes, "compressed_bytes": int(enc.nbytes),
            "compression_ratio": round(img.nbytes / enc.nbytes, 2)}


# ---------- A) snore-event segmentation on a spectrogram image ----------
def snore_events_from_spectrogram(S_db, sr, hop, max_hz=1000, min_len_s=0.15, merge_gap_s=0.25):
    """Treat the low-frequency band of the spectrogram as a grey image,
    smooth it, Otsu-threshold it and read connected regions as sound events."""
    freqs = np.linspace(0, sr / 2, S_db.shape[0])
    band = np.clip(S_db[freqs <= max_hz], -80, 0)     # fixed dB range -> stable grey levels
    gray = to_uint8(np.flipud(band))
    blurred = gaussian_blur(gray, 5)
    T, mask = threshold_otsu(blurred)
    mask = clean_mask(mask, 3)
    activity = (mask > 0).mean(axis=0)                # fraction of 'on' pixels per time column
    active = activity > 0.25
    events, start = [], None
    for i, on in enumerate(np.append(active, False)):
        if on and start is None:
            start = i
        elif not on and start is not None:
            t0, t1 = start * hop / sr, i * hop / sr
            if events and t0 - events[-1][1] <= merge_gap_s:
                events[-1] = (events[-1][0], round(t1, 2))
            elif t1 - t0 >= min_len_s:
                events.append((round(t0, 2), round(t1, 2)))
            start = None
    events = [e for e in events if e[1] - e[0] >= min_len_s]
    return {"gray": gray, "mask": mask, "otsu_T": T, "activity": activity, "events": events}


# ---------- B) sleep-motion detection by frame subtraction ----------
def motion_from_video(path, diff_thresh=25, min_area_frac=0.002, sample_fps=5, max_frames=3000):
    """Grey -> Gaussian blur -> |frame_t - frame_t-1| -> threshold -> dilate -> contours.
    Returns per-frame motion score, timeline of movement episodes and example frames."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps / sample_fps)))
    prev, idx, scores, times, examples = None, 0, [], [], []
    while len(scores) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            g = gaussian_blur(to_gray(frame), 21)
            if prev is not None:
                diff = subtract(g, prev)
                mask = cv2.dilate(threshold_global(diff, diff_thresh), None, iterations=2)
                frac = float((mask > 0).mean())
                scores.append(frac)
                times.append(idx / fps)
                if frac > min_area_frac and len(examples) < 3:
                    vis = frame.copy()
                    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for c in cnts:
                        if cv2.contourArea(c) > min_area_frac * mask.size:
                            x, y, w, h = cv2.boundingRect(c)
                            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    examples.append({"time": idx / fps, "frame": vis, "diff": diff, "mask": mask})
            prev = g
        idx += 1
    cap.release()
    scores, times = np.array(scores), np.array(times)
    moving = scores > min_area_frac
    episodes, start = [], None
    for t, m in zip(np.append(times, times[-1] + 1 if len(times) else 0), np.append(moving, False)):
        if m and start is None:
            start = t
        elif not m and start is not None:
            episodes.append((round(start, 2), round(t, 2)))
            start = None
    return {"fps": fps, "times": times, "scores": scores, "episodes": episodes,
            "moving_fraction": float(moving.mean()) if len(moving) else 0.0, "examples": examples}
