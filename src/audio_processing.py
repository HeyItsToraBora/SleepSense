"""
Audio analysis for snoring detection (Lectures 6 & 7).

Pipeline:
  1. Digitisation facts  -> sampling rate, bit depth, channels, file size (Lecture 6)
  2. Pre-processing      -> stereo->mono, resample everything to 16 kHz, normalise
  3. Time-domain features -> RMS / short-time energy, zero-crossing rate, amplitude envelope
  4. Frequency-domain     -> FFT spectrum, STFT spectrogram, Mel spectrogram, MFCCs,
                             spectral centroid / bandwidth / roll-off, band energy ratio
  5. Feature vector       -> fed to the NumPy neural network
"""
import io
import numpy as np
import librosa
import soundfile as sf

TARGET_SR = 16_000          # Lecture 7: ~16 kHz is the usual rate for microphones
N_MFCC = 20
FRAME = 1024
HOP = 256


def file_info(path_or_bytes):
    """Lecture 6: digital audio = sampling rate x bit depth x channels."""
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    info = sf.info(src)
    bits = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "PCM_U8": 8, "FLOAT": 32, "DOUBLE": 64}.get(info.subtype, 16)
    raw_bytes = info.frames * info.channels * bits // 8
    return {
        "sampling_rate_hz": info.samplerate,
        "channels": info.channels,
        "bit_depth": bits,
        "duration_s": round(info.duration, 3),
        "bit_rate_kbps": round(info.samplerate * bits * info.channels / 1000, 1),
        "uncompressed_size_kb": round(raw_bytes / 1024, 1),
        "format": f"{info.format} / {info.subtype}",
    }


def load_audio(path_or_bytes, sr=TARGET_SR, duration=None):
    """Load -> mono -> resample -> peak-normalise."""
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    y, orig_sr = sf.read(src, dtype="float32", always_2d=True)
    y = y.mean(axis=1)                                   # stereo -> mono
    if orig_sr != sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)
    if duration:
        y = y[: int(sr * duration)]
    peak = np.max(np.abs(y)) or 1.0
    return y / peak, sr


def fft_spectrum(y, sr):
    """Fourier transform: magnitude of each frequency in the whole clip."""
    mag = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    return freqs, mag


def spectrogram_db(y, sr):
    """STFT spectrogram in dB (time x frequency 'image' of the sound)."""
    S = np.abs(librosa.stft(y, n_fft=FRAME, hop_length=HOP))
    return librosa.amplitude_to_db(S, ref=np.max)


def mel_spectrogram_db(y, sr, n_mels=64):
    M = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=FRAME, hop_length=HOP, n_mels=n_mels)
    return librosa.power_to_db(M, ref=np.max)


def band_energy_ratio(y, sr, split_hz=1000):
    """BER: energy below split frequency / energy above it, per frame.
    Snoring energy sits mostly in the low band (~100-1000 Hz)."""
    S = np.abs(librosa.stft(y, n_fft=FRAME, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=FRAME)
    low = S[freqs < split_hz].sum(axis=0)
    high = S[freqs >= split_hz].sum(axis=0) + 1e-10
    return low / high


def frame_features(y, sr):
    """All frame-level features used in the lectures."""
    return {
        "rms": librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0],
        "zcr": librosa.feature.zero_crossing_rate(y, frame_length=FRAME, hop_length=HOP)[0],
        "centroid": librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=FRAME, hop_length=HOP)[0],
        "bandwidth": librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=FRAME, hop_length=HOP)[0],
        "rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=FRAME, hop_length=HOP)[0],
        "ber": band_energy_ratio(y, sr),
        "mfcc": librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=FRAME, hop_length=HOP),
    }


FEATURE_NAMES = (
    ["rms_mean", "rms_std", "zcr_mean", "zcr_std", "centroid_mean", "centroid_std",
     "bandwidth_mean", "rolloff_mean", "log_ber_mean"]
    + [f"mfcc{i+1}_mean" for i in range(N_MFCC)]
    + [f"mfcc{i+1}_std" for i in range(N_MFCC)]
)


def feature_vector(y, sr):
    """Summarise frame features into one fixed-length vector (mean / std)."""
    f = frame_features(y, sr)
    v = [f["rms"].mean(), f["rms"].std(), f["zcr"].mean(), f["zcr"].std(),
         f["centroid"].mean(), f["centroid"].std(), f["bandwidth"].mean(),
         f["rolloff"].mean(), np.log10(f["ber"] + 1e-10).mean()]
    v += list(f["mfcc"].mean(axis=1)) + list(f["mfcc"].std(axis=1))
    return np.array(v, dtype=float)


def split_into_windows(y, sr, window_s=1.0, hop_s=0.5):
    """Long night recording -> 1-second windows (the model was trained on 1 s clips)."""
    w, h = int(window_s * sr), int(hop_s * sr)
    if len(y) < w:
        y = np.pad(y, (0, w - len(y)))
    starts = range(0, len(y) - w + 1, h)
    return [(s / sr, y[s:s + w]) for s in starts]
