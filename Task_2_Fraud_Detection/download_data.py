"""
download_data.py

Small convenience script to fetch creditcard.csv, since the file is
~98 MB and sits right at GitHub's 100 MB hard limit, so it isn't
committed to this repository directly. Downloads it into dataset/.
"""

import os
import urllib.request

URL = (
    "https://raw.githubusercontent.com/nsethi31/"
    "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
)
DEST = os.path.join("dataset", "creditcard.csv")


def main():
    os.makedirs("dataset", exist_ok=True)
    if os.path.exists(DEST):
        print(f"{DEST} already exists, skipping download.")
        return

    print(f"Downloading dataset from {URL} ...")
    urllib.request.urlretrieve(URL, DEST)
    size_mb = os.path.getsize(DEST) / (1024 * 1024)
    print(f"Saved to {DEST} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
