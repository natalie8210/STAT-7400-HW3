"""
Fruit vs Vegetable Classification - Submission Script

USAGE:
    python scripts/submission.py --raw_dir <path_to_images> [--output_csv <path_to_output_csv>]

DESCRIPTION:
    This script trains a classification model using the provided training dataset
    and generates predictions for a folder of unseen images.

REQUIREMENTS:
    Before running this script, ensure the training data has been set up:

    - The directory `data/raw/` must contain the training images organized into subfolders.
    - Each subfolder should contain image files (.jpg, .jpeg, .png).
    - Labels must be available in `labels/fruit_labels_metadata.csv`.

    Setup instructions for obtaining and organizing the training data are provided
    in the project README.

INPUT:
    --raw_dir:
        Path to a directory containing images to classify.
        Images may be directly in the folder or inside subfolders.

OUTPUT:
    A CSV file with two columns:
        image_id,prediction

    where prediction is either 'fruit' or 'vegetable'.

    If --output_csv is not provided, the file will be saved to:
        results/test_predictions.csv

EXAMPLES:
    # Using default output location
    python scripts/submission.py --raw_dir data/testing

    # Specifying a custom output file
    python scripts/submission.py --raw_dir data/testing --output_csv my_preds.csv
"""

from pathlib import Path
import argparse
import warnings

import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=FutureWarning)

from preprocess_utils import extract_features_from_image

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
TRAIN_IMAGE_DIR = Path("data/raw")
TRAIN_LABELS_PATH = Path("labels/fruit_labels_metadata.csv")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FEATURES_OUT = OUTPUT_DIR / "train_features_generated.csv"
TRAIN_FAILURES_OUT = OUTPUT_DIR / "train_feature_failures.csv"
MODEL_OUT = OUTPUT_DIR / "final_extra_trees_model.joblib"

TARGET_COL = "is_fruit"
VALID_EXTS = {".jpg", ".jpeg", ".png"}

FINAL_MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 10,
    "max_features": "log2",
    "min_samples_leaf": 1,
    "random_state": 42
}

EXPECTED_FEATURE_LEN = 94

# --------------------------------------------------
# HELPERS
# --------------------------------------------------
def get_image_paths(raw_dir: Path):
    image_paths = []

    for item in raw_dir.iterdir():
        if item.is_file() and item.suffix.lower() in VALID_EXTS:
            image_paths.append(item)
        elif item.is_dir():
            for file in item.iterdir():
                if file.is_file() and file.suffix.lower() in VALID_EXTS:
                    image_paths.append(file)

    return sorted(image_paths)

def vector_to_dict(feature_vector, prefix="f"):
    return {f"{prefix}_{i}": float(val) for i, val in enumerate(feature_vector)}

def build_feature_table(image_root, labels_path=None):
    image_root = Path(image_root)
    image_paths = get_image_paths(image_root)

    labels_df = None
    if labels_path is not None:
        labels_df = pd.read_csv(labels_path)
        labels_df = labels_df.loc[:, ~labels_df.columns.str.contains(r"^Unnamed")]
        labels_df["image_id"] = labels_df["image_id"].astype(str)

    rows = []
    failures = []

    for img_path in image_paths:
        image_id = img_path.stem

        try:
            feature_vector, best_mask, best_score, best_params = extract_features_from_image(img_path)

            if len(feature_vector) != EXPECTED_FEATURE_LEN:
                raise ValueError(
                    f"Inconsistent feature length. Expected {EXPECTED_FEATURE_LEN}, got {len(feature_vector)}"
                )

            row = {"image_id": image_id}

            if labels_df is not None:
                match = labels_df[labels_df["image_id"] == image_id]
                if len(match) == 1:
                    row[TARGET_COL] = match.iloc[0][TARGET_COL]
                else:
                    raise ValueError(f"Could not find unique label for image_id={image_id}")

            row.update(vector_to_dict(feature_vector, prefix="f"))
            rows.append(row)

        except Exception as e:
            failures.append({
                "image_id": image_id,
                "file_path": str(img_path),
                "error": str(e)
            })

    features_df = pd.DataFrame(rows)
    failures_df = pd.DataFrame(failures)

    return features_df, failures_df

def normalize_target(series):
    if series.dtype == bool:
        return series.astype(int)
    if series.dtype == object:
        return series.astype(str).str.upper().map({
            "TRUE": 1,
            "FALSE": 0,
            "FRUIT": 1,
            "VEGETABLE": 0
        })
    return series.astype(int)

# --------------------------------------------------
# MAIN
# --------------------------------------------------
def main(raw_dir, output_csv):
    raw_dir = Path(raw_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # 1. Build training features
    train_df, train_failures = build_feature_table(
        image_root=TRAIN_IMAGE_DIR,
        labels_path=TRAIN_LABELS_PATH
    )

    train_df.to_csv(TRAIN_FEATURES_OUT, index=False)
    train_failures.to_csv(TRAIN_FAILURES_OUT, index=False)

    print(f"Training feature table shape: {train_df.shape}")
    print(f"Training failures: {len(train_failures)}")

    if len(train_df) == 0:
        raise ValueError("No training rows were successfully processed.")

    # 2. Prep target
    train_df[TARGET_COL] = normalize_target(train_df[TARGET_COL])

    if train_df[TARGET_COL].isna().any():
        raise ValueError(f"Some values in {TARGET_COL} could not be mapped to numeric labels.")

    feature_cols = sorted(
        [c for c in train_df.columns if c.startswith("f_")],
        key=lambda x: int(x.split("_")[1])
    )

    X_train = train_df[feature_cols].copy()
    y_train = train_df[TARGET_COL].astype(int).copy()

    fallback_class = int(y_train.mode().iloc[0])
    fallback_label = "fruit" if fallback_class == 1 else "vegetable"

    # 3. Train final model
    final_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(**FINAL_MODEL_PARAMS))
    ])

    final_model.fit(X_train, y_train)
    joblib.dump(final_model, MODEL_OUT)

    print("Final model trained and saved.")

    # 4. Build test features
    test_df, test_failures = build_feature_table(
        image_root=raw_dir,
        labels_path=None
    )

    print(f"Test feature table shape: {test_df.shape}")
    print(f"Test failures: {len(test_failures)}")

    predictions = []

    # 5. Predict on successful test images
    if len(test_df) > 0:
        X_test = test_df[feature_cols].copy()
        test_pred = final_model.predict(X_test)

        for image_id, pred in zip(test_df["image_id"], test_pred):
            predictions.append({
                "image_id": image_id,
                "prediction": "fruit" if int(pred) == 1 else "vegetable"
            })

    # 6. Add fallback predictions for failed test images
    if len(test_failures) > 0:
        for image_id in test_failures["image_id"]:
            predictions.append({
                "image_id": image_id,
                "prediction": fallback_label
            })

    predictions_df = pd.DataFrame(predictions)

    if len(predictions_df) == 0:
        raise ValueError("No predictions were generated. Check input directory and preprocessing.")

    predictions_df = predictions_df.sort_values("image_id").reset_index(drop=True)
    predictions_df.to_csv(output_csv, index=False)

    print(f"Saved predictions to: {output_csv}")
    print(predictions_df.head())

# --------------------------------------------------
# CLI
# --------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fruit vs Vegetable Classification")
    parser.add_argument(
        "--raw_dir",
        type=str,
        required=True,
        help="Path to directory containing unseen images to classify"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="results/test_predictions.csv",
        help="Path to output CSV file (default: results/test_predictions.csv)"
    )

    args = parser.parse_args()
    main(raw_dir=args.raw_dir, output_csv=args.output_csv)
