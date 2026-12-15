"""Prepare training windows from DeepSense 6G Scenario 23.

Preserve the original sequence ordering, min-max normalization, and
seed-42 window split. Only the 75% training pool is exported.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path("scenario23_dev")
T_IN = 8
T_OUT = 5
SEED = 42


def read_txt(path):
    with (DATA_DIR / path).open("r") as f:
        return [[float(x) for x in line.strip().split()] for line in f]


def normalize(value, low, high):
    return (value - low) / (high - low + 1e-8)


def main():
    df = pd.read_csv(DATA_DIR / "scenario23.csv")

    # Preserve the four numeric input features used by the original model:
    # latitude, longitude, distance, and height.
    loc = [read_txt(p) for p in df["unit2_loc"]]
    distances = [read_txt(p)[0][0] for p in df["unit2_distance"]]
    heights = [read_txt(p)[0][0] for p in df["unit2_height"]]
    lats = [a[0][0] for a in loc]
    lons = [a[1][0] for a in loc]

    def norm_all(values):
        lo, hi = min(values), max(values)
        return [normalize(v, lo, hi) for v in values]

    df = df.copy()
    df["_loc"] = list(zip(norm_all(lats), norm_all(lons)))
    df["_distance"] = norm_all(distances)
    df["_height"] = norm_all(heights)

    rows = []
    for seq_id in sorted(df["seq_index"].unique()):
        group = df[df["seq_index"] == seq_id].sort_values("index")
        for start in range(len(group) - T_IN - T_OUT + 1):
            history = group.iloc[start:start + T_IN]
            future = group.iloc[start + T_IN:start + T_IN + T_OUT]
            rows.append({
                "unit1_rgb": [
                    (DATA_DIR / p.lstrip("./")).as_posix().replace("\\", "/")
                    for p in history["unit1_rgb"]
                ],
                "unit2_loc": [list(p) for p in history["_loc"]],
                "unit2_distance": [[v] for v in history["_distance"]],
                "unit2_height": [[v] for v in history["_height"]],
                "unit1_beam_index": [[int(v)] for v in future["unit1_beam_index"]],
            })

    windows = pd.DataFrame(rows)
    # Keep the same training pool as the original repository. The held-out
    # windows are not exported; validation is handled inside main.py.
    held_out = windows.sample(frac=0.25, random_state=SEED)
    training = windows.drop(held_out.index)
    training.to_csv("data_windows.csv", index=False)
    print(f"Total windows: {len(windows)}; training pool: {len(training)}")


if __name__ == "__main__":
    main()
