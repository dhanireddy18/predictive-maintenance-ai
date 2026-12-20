"""Download the official UCI AI4I 2020 dataset archive."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"

def main():
    DATA_DIR.mkdir(exist_ok=True)
    archive = DATA_DIR / "ai4i2020_download.zip"
    print("Downloading UCI AI4I 2020 dataset...")
    urlretrieve(URL, archive)
    with ZipFile(archive) as zf:
        candidates = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not candidates:
            raise RuntimeError("No CSV file was found in the UCI archive.")
        # Extract the first CSV to the expected stable filename.
        with zf.open(candidates[0]) as src, (DATA_DIR / "ai4i2020.csv").open("wb") as dst:
            shutil.copyfileobj(src, dst)
    archive.unlink(missing_ok=True)
    print(f"Dataset saved to {DATA_DIR / 'ai4i2020.csv'}")

if __name__ == "__main__":
    main()
