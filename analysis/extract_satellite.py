
from pathlib import Path

import pandas as pd
import rasterio
from rasterio.warp import transform

# Input data
GROUNDWATER_FILE = Path("data/processed/groundwater2025.csv")
SATELLITE_DIR = Path("data/raw/satellite")

# Load groundwater stations
df = pd.read_csv(GROUNDWATER_FILE)

stations = (
    df[["Station Code", "Latitude", "Longitude"]]
    .dropna()
    .drop_duplicates(subset=["Station Code"])
    .reset_index(drop=True)
)

print(f"Total unique stations: {len(stations)}")

# Convert coordinates and check scene coverage
results = stations.copy()

for scene_dir in sorted(SATELLITE_DIR.iterdir()):
    if not scene_dir.is_dir() or not scene_dir.name.isdigit():
        continue

    band_file = scene_dir / "BAND2.tif"

    if not band_file.exists():
        print(f"Missing: {band_file}")
        continue

    with rasterio.open(band_file) as src:
        xs, ys = transform(
            "EPSG:4326",
            src.crs,
            stations["Longitude"].tolist(),
            stations["Latitude"].tolist()
        )

        inside = []

        for x, y in zip(xs, ys):
            row, col = src.index(x, y)

            inside.append(
                0 <= row < src.height and
                0 <= col < src.width
            )

    column = f"scene_{scene_dir.name}"
    results[column] = inside

    covered = sum(inside)

    print(f"\nScene {scene_dir.name}")
    print(f"Covered stations: {covered}/{len(stations)}")
    print(f"Coverage: {covered / len(stations) * 100:.2f}%")

# Combined coverage
scene_columns = [
    col for col in results.columns
    if col.startswith("scene_")
]

results["covered_by_any_scene"] = results[scene_columns].any(axis=1)

total_covered = results["covered_by_any_scene"].sum()

print("\n" + "=" * 50)
print("COMBINED SATELLITE COVERAGE")
print("=" * 50)
print(f"Covered stations: {total_covered}/{len(stations)}")
print(f"Uncovered stations: {len(stations) - total_covered}")
print(f"Coverage: {total_covered / len(stations) * 100:.2f}%")

# Save detailed report
output = Path("data/processed/satellite_station_coverage.csv")
output.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(output, index=False)

print(f"\nReport saved: {output}")
