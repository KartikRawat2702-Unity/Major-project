from pathlib import Path
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

print("Downloading UCI Online Retail dataset...")
dataset = fetch_ucirepo(id=352)

# UCI exposes the feature table through the package.
df = dataset.data.features
output = RAW / "online_retail.csv"
df.to_csv(output, index=False)

print(f"Saved {len(df):,} rows to: {output}")
print(df.head())
