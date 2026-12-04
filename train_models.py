"""Step 3 - Train, tune, compare and evaluate Random Forest and KNN.

What this script does:
  1. Loads data/processed/landmarks_clean.csv (run prepare_dataset.py first).
  2. Holds out whole people (or sessions) as an unseen test set, so the score
     measures how well the model works for someone it has never seen.
  3. Tunes each model with grouped cross-validation on the training people only
     (the validation step): Random Forest over the number of trees and max depth,
     KNN over the number of neighbours, weighting and feature scaling, and both over
     the feature mode (raw coordinates vs wrist-normalised).
  4. Selects the model with the better *cross-validation* macro F1, then reports
     both models on the same untouched test set.
  5. Writes metrics, classification reports, confusion matrices, parameter sweep
     plots, landmark importance and a confidence-threshold curve to reports/, and
     saves the selected model to models/vaanisetu_model.joblib.

Usage:
    python train_models.py
    python train_models.py --test-people p03 p07     # choose who is held out
    python train_models.py --quick                    # smaller grid for a fast check
"""
import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             precision_recall_fscore_support)
from sklearn.model_selection import (GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold,
                                     StratifiedKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from vaanisetu import config, plots
from vaanisetu.features import FEATURE_MODES, LandmarkNormalizer

SEED = 42


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-size", type=float, default=0.25, help="share of people held out for testing")
    ap.add_argument("--test-people", nargs="+", help="explicit person IDs to hold out")
    ap.add_argument("--quick", action="store_true", help="small hyper-parameter grid")
    ap.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD)
    return ap.parse_args()


# ----------------------------------------------------------------------------- split
def split_data(df, args):
    """Return train/test indices, the grouping column and a description of the split."""
    group_col = "person" if df["person"].nunique() >= 3 else "session"
    groups = df[group_col]
    classes = set(df["label"])

    if args.test_people:
        test_mask = df["person"].isin(args.test_people)
        if not test_mask.any():
            raise SystemExit(f"None of {args.test_people} found in the data.")
        return np.where(~test_mask)[0], np.where(test_mask)[0], "person", \
            f"held-out people: {', '.join(args.test_people)}"

    if groups.nunique() >= 3:
        # Try a few random splits and keep the first where both sides have every class.
        for seed in range(SEED, SEED + 200):
            gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=seed)
            tr, te = next(gss.split(df, df["label"], groups))
            if set(df["label"].iloc[tr]) == classes and set(df["label"].iloc[te]) == classes:
                held = sorted(df[group_col].iloc[te].unique())
                return tr, te, group_col, f"held-out {'people' if group_col == 'person' else 'sessions'}: {', '.join(map(str, held))}"
        print(f"Warning: no {group_col} split covers every class on both sides; using the last one.")
        held = sorted(df[group_col].iloc[te].unique())
        return tr, te, group_col, f"held-out {'people' if group_col == 'person' else 'sessions'}: {', '.join(map(str, held))}"

    print("\n" + "!" * 78)
    print("WARNING: fewer than 3 people/sessions. Falling back to a random row split.")
    print("Test scores will be optimistic: near-identical frames of the same person end up")
    print("in both train and test. Collect data from more people before reporting results.")
    print("!" * 78 + "\n")
    tr, te = train_test_split(np.arange(len(df)), test_size=args.test_size,
                              stratify=df["label"], random_state=SEED)
    return tr, te, None, "random row split (NOT person-independent)"


def make_cv(train_df, group_col):
    if group_col and train_df[group_col].nunique() >= 3:
        n = min(5, train_df[group_col].nunique())
        return StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED), train_df[group_col], \
            f"{n}-fold grouped by {group_col}"
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED), None, "5-fold stratified (rows)"


# ----------------------------------------------------------------------------- models
def model_grids(quick):
    rf = Pipeline([
        ("features", LandmarkNormalizer()),
        ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced")),
    ])
    knn = Pipeline([
        ("features", LandmarkNormalizer()),
        ("scaler", "passthrough"),
        ("clf", KNeighborsClassifier()),
    ])
    if quick:
        rf_grid = {"features__mode": list(FEATURE_MODES), "clf__n_estimators": [50, 200],
                   "clf__max_depth": [None, 10]}
        knn_grid = {"features__mode": list(FEATURE_MODES), "scaler": ["passthrough", StandardScaler()],
                    "clf__n_neighbors": [3, 7], "clf__weights": ["distance"]}
    else:
        rf_grid = {"features__mode": list(FEATURE_MODES), "clf__n_estimators": [25, 50, 100, 200, 400],
                   "clf__max_depth": [None, 8, 16]}
        knn_grid = {"features__mode": list(FEATURE_MODES),
                    "scaler": ["passthrough", StandardScaler(), MinMaxScaler()],
                    "clf__n_neighbors": [1, 3, 5, 7, 9, 15, 25], "clf__weights": ["uniform", "distance"]}
    return {"Random Forest": (rf, rf_grid), "KNN": (knn, knn_grid)}


def scaler_name(s):
    return "none" if isinstance(s, str) else type(s).__name__.replace("Scaler", "")


def tidy_cv_results(search):
    res = pd.DataFrame(search.cv_results_)
    out = pd.DataFrame({k.replace("param_", "").replace("clf__", "").replace("features__", "feature_"): res[k]
                        for k in res if k.startswith("param_")})
    if "scaler" in out:
        out["scaler"] = out["scaler"].map(scaler_name)
    if "max_depth" in out:
        out["max_depth"] = out["max_depth"].map(lambda d: "none" if d is None or pd.isna(d) else str(int(d)))
    for k in ["mean_test_f1_macro", "std_test_f1_macro", "mean_test_accuracy", "std_test_accuracy",
              "mean_fit_time", "rank_test_f1_macro"]:
        out[k] = res[k]
    return out.sort_values("rank_test_f1_macro")


def test_metrics(model, X, y):
    clf = model.named_steps["clf"]
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1   # real-time use predicts one frame at a time; threads only add overhead
    pred = model.predict(X)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    one = X.iloc[[0]]
    t = time.perf_counter()
    for _ in range(100):
        model.predict_proba(one)
    latency_ms = (time.perf_counter() - t) * 10
    return pred, {"accuracy": accuracy_score(y, pred), "precision_macro": p, "recall_macro": r,
                  "f1_macro": f, "latency_ms_per_frame": latency_ms}


def threshold_curve(model, X, y):
    proba = model.predict_proba(X)
    conf = proba.max(axis=1)
    pred = model.classes_[proba.argmax(axis=1)]
    rows = []
    for t in np.round(np.arange(0, 1.0, 0.05), 2):
        keep = conf >= t
        rows.append({"threshold": t, "share_accepted": keep.mean(),
                     "accuracy_on_accepted": (pred[keep] == np.asarray(y)[keep]).mean() if keep.any() else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    if not config.CLEAN_CSV.exists():
        raise SystemExit("No clean dataset found. Run: python prepare_dataset.py")
    df = pd.read_csv(config.CLEAN_CSV)
    labels = [g for g in config.GESTURES if g in set(df["label"])]
    out = config.REPORTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    tr, te, group_col, split_desc = split_data(df, args)
    train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    X_train, y_train = train[config.MODEL_INPUT_COLS], train["label"]
    X_test, y_test = test[config.MODEL_INPUT_COLS], test["label"]
    cv, cv_groups, cv_desc = make_cv(train, group_col)

    print(f"Samples: {len(df)}  classes: {len(labels)}  people: {df['person'].nunique()}")
    print(f"Test split: {split_desc}  (train {len(train)}, test {len(test)})")
    print(f"Validation: {cv_desc}\n")

    results, fitted, cv_tables = [], {}, {}
    for name, (pipe, grid) in model_grids(args.quick).items():
        n_combos = int(np.prod([len(v) for v in grid.values()]))
        print(f"Tuning {name}: {n_combos} parameter combinations x {cv.get_n_splits()} folds ...")
        search = GridSearchCV(pipe, grid, cv=cv, scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
                              refit="f1_macro", n_jobs=-1)
        t = time.perf_counter()
        search.fit(X_train, y_train, groups=cv_groups)
        train_time = time.perf_counter() - t
        table = tidy_cv_results(search)
        cv_tables[name] = table
        slug = name.lower().replace(" ", "_")
        table.to_csv(out / f"cv_results_{slug}.csv", index=False)

        model = search.best_estimator_
        pred, metrics = test_metrics(model, X_test, y_test)
        best_params = {k: (scaler_name(v) if k == "scaler" else v) for k, v in search.best_params_.items()}
        results.append({"model": name, "cv_f1_macro": search.best_score_,
                        "cv_f1_std": float(table.iloc[0]["std_test_f1_macro"]),
                        **metrics, "search_seconds": train_time, "best_params": best_params})
        fitted[name] = model

        report = classification_report(y_test, pred, labels=labels, digits=3, zero_division=0)
        (out / f"classification_report_{slug}.txt").write_text(
            f"{name} - test set ({split_desc})\nBest params: {best_params}\n\n{report}")
        plots.confusion_matrix_png(y_test, pred, labels, f"{name} - confusion matrix (test)",
                                   out / f"confusion_matrix_{slug}.png")
        print(f"  best CV macro F1 {search.best_score_:.3f} | test accuracy {metrics['accuracy']:.3f}, "
              f"macro F1 {metrics['f1_macro']:.3f} | {best_params}\n")

    # ---- hyper-parameter sweep plots (best setting of the parameters not on the x axis)
    rf_t = cv_tables["Random Forest"]
    plots.sweep_png(rf_t, "n_estimators", "max_depth", "feature_mode",
                    "Random Forest: number of trees vs cross-validated F1", "Number of trees",
                    out / "sweep_random_forest.png", xlog=True)
    knn_t = cv_tables["KNN"]
    best_w = knn_t.iloc[0]["weights"]
    plots.sweep_png(knn_t[knn_t["weights"] == best_w], "n_neighbors", "scaler", "feature_mode",
                    f"KNN: number of neighbours vs cross-validated F1 (weights = {best_w})",
                    "Number of neighbours (k)", out / "sweep_knn.png")

    # ---- feature-mode experiment: best CV score per model and mode
    mode_rows = [{"model": n, "feature_mode": m, "best_cv_f1_macro": t[t["feature_mode"] == m]["mean_test_f1_macro"].max()}
                 for n, t in cv_tables.items() for m in FEATURE_MODES]
    mode_table = pd.DataFrame(mode_rows).pivot(index="model", columns="feature_mode", values="best_cv_f1_macro")
    mode_table.to_csv(out / "feature_mode_experiment.csv")

    # ---- comparison and selection (by validation score, not test score)
    comp = pd.DataFrame(results)
    comp.drop(columns="best_params").to_csv(out / "model_comparison.csv", index=False)
    plots.model_comparison_png(comp, out / "model_comparison.png")
    best = comp.sort_values(["cv_f1_macro", "latency_ms_per_frame"], ascending=[False, True]).iloc[0]
    model = fitted[best["model"]]

    plots.landmark_importance_png(fitted["Random Forest"].named_steps["clf"].feature_importances_,
                                  out / "landmark_importance.png")

    curve = threshold_curve(model, X_test, y_test)
    curve.to_csv(out / "threshold_curve.csv", index=False)
    plots.threshold_png(curve, args.threshold, out / "threshold_curve.png")

    bundle = {
        "pipeline": model, "model_name": best["model"], "classes": list(model.classes_),
        "input_columns": config.MODEL_INPUT_COLS, "threshold": args.threshold,
        "best_params": best["best_params"], "cv_f1_macro": float(best["cv_f1_macro"]),
        "test_metrics": {k: float(best[k]) for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]},
        "split": split_desc, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": len(train), "n_test": len(test),
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.FINAL_MODEL_PATH)
    for name, m in fitted.items():
        joblib.dump(m, config.MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib")

    metrics_json = {r["model"]: {k: v for k, v in r.items() if k != "model"} for r in results}
    metrics_json["selected"] = best["model"]
    metrics_json["split"] = split_desc
    metrics_json["validation"] = cv_desc
    (out / "metrics.json").write_text(json.dumps(metrics_json, indent=2, default=str))

    write_summary(out, comp, best, mode_table, split_desc, cv_desc, df, train, test, curve, args.threshold)
    print(comp.drop(columns="best_params").round(3).to_string(index=False))
    print(f"\nSelected: {best['model']} (higher cross-validated macro F1).")
    print(f"Saved model to {config.FINAL_MODEL_PATH} and reports to {out}/")


def write_summary(out, comp, best, mode_table, split_desc, cv_desc, df, train, test, curve, thr):
    row = curve[curve["threshold"] == round(thr, 2)]
    thr_line = ""
    if len(row):
        r = row.iloc[0]
        thr_line = (f"At the confidence threshold of {thr:.2f}, {r['share_accepted']:.0%} of test predictions are "
                    f"accepted, and {r['accuracy_on_accepted']:.1%} of those are correct.")
    cols = ["model", "cv_f1_macro", "accuracy", "precision_macro", "recall_macro", "f1_macro", "latency_ms_per_frame"]
    table = comp[cols].round(3).to_markdown(index=False) if _has_tabulate() else comp[cols].round(3).to_string(index=False)
    params = "\n".join(f"- **{r['model']}**: `{r['best_params']}`" for _, r in comp.iterrows())
    text = f"""# VaaniSetu AI - model evaluation summary

Generated {datetime.now():%Y-%m-%d %H:%M}.

## Data
- {len(df)} clean samples, {df['label'].nunique()} gestures, {df['person'].nunique()} people, {df['session'].nunique()} sessions.
- Test set: {split_desc}. Train {len(train)} / test {len(test)} samples.
- Validation (hyper-parameter tuning): {cv_desc} cross-validation on the training data only.

## Results on the unseen test set (macro averages)
{table}

Selected model: **{best['model']}**, chosen by cross-validated macro F1 so that the test set stays an
unbiased final check. Latency is the time to predict one frame on this machine.

## Best hyper-parameters
{params}

## Feature preparation experiment (best cross-validated macro F1)
{mode_table.round(3).to_string()}

`raw` = MediaPipe coordinates as given; `wrist` = wrist-centred, scaled by hand size, left hands mirrored.

## Confidence threshold
{thr_line}

## Figures
- `confusion_matrix_random_forest.png`, `confusion_matrix_knn.png`
- `model_comparison.png`, `sweep_random_forest.png`, `sweep_knn.png`
- `threshold_curve.png`, `landmark_importance.png` (Random Forest)
"""
    (out / "summary.md").write_text(text)


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
