import os

import requests

DATA_DIR = "data"
FILES = {
    "results.csv": "https://raw.githubusercontent.com/martj42/international_results/master/results.csv",
    "shootouts.csv": "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv",
    "goalscorers.csv": "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv",
}

os.makedirs(DATA_DIR, exist_ok=True)

for filename, url in FILES.items():
    print(f"Downloading {filename}...")
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    path = os.path.join(DATA_DIR, filename)
    with open(path, "wb") as f:
        f.write(r.content)
    lines = r.text.count("\n")
    print(f"  {filename} — {lines:,} rows")

print(f"\nAll files saved to {DATA_DIR}/")
