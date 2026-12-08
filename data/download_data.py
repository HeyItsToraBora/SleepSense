"""
Download the two Kaggle datasets used by SleepSense into data/raw/.

    python data/download_data.py

1) Sleep Health and Lifestyle Dataset - https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset
2) Snoring Dataset (Tareq Khan)       - https://www.kaggle.com/datasets/tareqkhanemu/snoring

The script first tries the official Kaggle API (kagglehub). If Kaggle can't be reached
(no internet / no Kaggle login), it falls back to public GitHub copies of the SAME files.
The project folder already contains the data, so you only need this to re-download it.
"""
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
SLEEP_CSV = RAW / "Sleep_health_and_lifestyle_dataset.csv"
SNORE_DIR = RAW / "snoring"

MIRROR_SLEEP = "https://raw.githubusercontent.com/Imrane-98/EDA-Python/main/Sleep_health_and_lifestyle_dataset.csv"
MIRROR_SNORE = "https://raw.githubusercontent.com/Trinity1804/Snoresense/main/dataset/{label}/{label}_{i}.wav"


def from_kaggle():
    import kagglehub  # pip install kagglehub  (log in with: kagglehub.login() or ~/.kaggle/kaggle.json)
    sleep = Path(kagglehub.dataset_download("uom190346a/sleep-health-and-lifestyle-dataset"))
    shutil.copy(next(sleep.rglob("*.csv")), SLEEP_CSV)
    snore = Path(kagglehub.dataset_download("tareqkhanemu/snoring"))
    for label in ("0", "1"):
        src = next(p for p in snore.rglob(label) if p.is_dir())
        (SNORE_DIR / label).mkdir(parents=True, exist_ok=True)
        for wav in src.glob("*.wav"):
            shutil.copy(wav, SNORE_DIR / label / wav.name)


def from_mirror():
    urllib.request.urlretrieve(MIRROR_SLEEP, SLEEP_CSV)
    jobs = []
    for label in ("0", "1"):
        (SNORE_DIR / label).mkdir(parents=True, exist_ok=True)
        jobs += [(MIRROR_SNORE.format(label=label, i=i), SNORE_DIR / label / f"{label}_{i}.wav") for i in range(500)]
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda j: j[1].exists() or urllib.request.urlretrieve(*j), jobs))


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        from_kaggle()
        print("Downloaded from Kaggle.")
    except Exception as e:                                 # noqa: BLE001
        print(f"Kaggle download failed ({e}); using GitHub mirror of the same Kaggle files...", file=sys.stderr)
        from_mirror()
    n = len(list(SNORE_DIR.rglob("*.wav")))
    print(f"OK: {SLEEP_CSV.name} + {n} snoring WAV files in {RAW}")
