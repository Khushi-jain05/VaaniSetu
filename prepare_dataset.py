"""Step 2 - Preprocessing: merge, clean and summarise the raw landmark CSVs.

Reads every CSV in data/raw/, then:
  * drops rows with missing or non-numeric landmark values,
  * drops rows with impossible coordinates (far outside the frame),
  * drops exact duplicate rows,
  * keeps only labels listed in config.GESTURES (others are reported),
  * encodes labels as integers (label_id) and saves the mapping,
  * writes data/processed/landmarks_clean.csv and a dataset report in reports/.

Usage:
    python prepare_dataset.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from vaanisetu import config


def load_raw() -> pd.DataFrame:
    files = sorted(config.RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files in {config.RAW_DIR}. Run collect_data.py first.")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df["raw_file"] = f.name
        frames.append(df)
        print(f"  {f.name:<40} {len(df):>6} rows")
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"rows_loaded": len(df)}

    missing_cols = [c for c in config.MODEL_INPUT_COLS + config.META_COLS if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Raw data is missing columns: {missing_cols[:5]} ...")

    df[config.MODEL_INPUT_COLS] = df[config.MODEL_INPUT_COLS].apply(pd.to_numeric, errors="coerce")
    n = len(df)
    df = df.dropna(subset=config.MODEL_INPUT_COLS + ["label", "person", "session"])
    log["dropped_missing"] = n - len(df)

    xy = [c for c in config.LANDMARK_COLS if c[0] in "xy"]
    n = len(df)
    df = df[((df[xy] > -0.5) & (df[xy] < 1.5)).all(axis=1)]
    log["dropped_out_of_range"] = n - len(df)

    n = len(df)
    df = df.drop_duplicates(subset=config.MODEL_INPUT_COLS + ["label"])
    log["dropped_duplicates"] = n - len(df)

    df["label"] = df["label"].astype(str).str.strip()
    unknown = sorted(set(df["label"]) - set(config.GESTURES))
    n = len(df)
    df = df[df["label"].isin(config.GESTURES)]
    log["dropped_unlisted_labels"] = n - len(df)
    log["unlisted_labels"] = unknown

    df = df.reset_index(drop=True)
    log["rows_clean"] = len(df)
    return df, log


def main():
    print("Loading raw data:")
    df, log = clean(load_raw())

    labels = [g for g in config.GESTURES if g in set(df["label"])]
    label_map = {g: i for i, g in enumerate(labels)}
    df.insert(df.columns.get_loc("label") + 1, "label_id", df["label"].map(label_map))

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_CSV, index=False)
    (config.REPORTS_DIR / "label_map.json").write_text(json.dumps(label_map, indent=2))

    by_person = pd.crosstab(df["label"], df["person"], margins=True, margins_name="Total")
    by_person = by_person.reindex(labels + ["Total"])
    by_person.to_csv(config.REPORTS_DIR / "dataset_summary.csv")

    log.update(classes=len(labels), people=int(df["person"].nunique()),
               sessions=int(df["session"].nunique()),
               left_hand_share=round(float(df["is_left"].mean()), 3) if len(df) else 0)
    (config.REPORTS_DIR / "cleaning_log.json").write_text(json.dumps(log, indent=2))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    by_person.drop(index="Total", columns="Total").plot.bar(stacked=True, ax=ax, width=0.75)
    ax.set_title("Samples per gesture, by person")
    ax.set_xlabel("")
    ax.set_ylabel("Samples")
    ax.legend(title="Person", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "class_distribution.png", dpi=150)

    print("\nCleaning log:")
    for k, v in log.items():
        print(f"  {k:<26} {v}")
    print("\nSamples per gesture and person:")
    print(by_person.to_string())
    counts = df["label"].value_counts()
    if len(counts) and counts.max() > 2 * counts.min():
        print("\nWarning: classes are imbalanced (largest > 2x smallest). Collect more of:",
              ", ".join(counts[counts < counts.max() / 2].index))
    if df["person"].nunique() < 3:
        print("\nWarning: fewer than 3 people. Collect from more people to test generalisation "
              "to new users (the PRD's person-wise split needs several).")
    print(f"\nSaved {len(df)} clean rows to {config.CLEAN_CSV}")


if __name__ == "__main__":
    main()
