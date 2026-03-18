from pathlib import Path
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from scripts.preprocessing_utils import extract_features_from_image

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
TRAIN_IMAGE_DIR = Path("data/raw")
TRAIN_LABELS_PATH = Path("labels/fruit_labels_metadata.csv")
TEST_IMAGE_DIR = Path("data/testing")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FEATURES_OUT = OUTPUT_DIR / "train_features_generated.csv"
TEST_FEATURES_OUT = OUTPUT_DIR / "test_features_generated.csv"
TRAIN_FAILURES_OUT = OUTPUT_DIR / "train_feature_failures.csv"
TEST_FAILURES_OUT = OUTPUT_DIR / "test_feature_failures.csv"
PREDICTIONS_OUT = OUTPUT_DIR / "test_predictions.csv"
MODEL_OUT = OUTPUT_DIR / "final_extra_trees_model.joblib"

TARGET_COL = "is_fruit"

# final chosen params
FINAL_MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 10,
    "max_features": "log2",
    "min_samples_leaf": 1,
    "random_state": 42
}

VALID_EXTS = {".jpg", ".jpeg", ".png"}

# --------------------------------------------------
# 1. BUILD TRAINING FEATURES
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

    expected_len = 94

    for img_path in image_paths:
        image_id = img_path.stem

        try:
            feature_vector, best_mask, best_score, best_params = extract_features_from_image(img_path)

            if expected_len is None:
                expected_len = len(feature_vector)

            if len(feature_vector) != expected_len:
                raise ValueError(
                    f"Inconsistent feature length. Expected {expected_len}, got {len(feature_vector)}"
                )

            row = {"image_id": image_id}

            if labels_df is not None:
                match = labels_df[labels_df["image_id"] == image_id]
                if len(match) == 1:
                    row["is_fruit"] = match.iloc[0]["is_fruit"]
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


train_df, train_failures = build_feature_table(
    image_root=TRAIN_IMAGE_DIR,
    labels_path=TRAIN_LABELS_PATH
)

train_df.to_csv(TRAIN_FEATURES_OUT, index=False)
train_failures.to_csv(TRAIN_FAILURES_OUT, index=False)

print(f"Training feature table shape: {train_df.shape}")
print(f"Training failures: {len(train_failures)}")

# --------------------------------------------------
# 2. PREP TARGET
# --------------------------------------------------
if train_df[TARGET_COL].dtype == bool:
    train_df[TARGET_COL] = train_df[TARGET_COL].astype(int)
elif train_df[TARGET_COL].dtype == object:
    train_df[TARGET_COL] = train_df[TARGET_COL].astype(str).str.upper().map({
        "TRUE": 1,
        "FALSE": 0,
        "FRUIT": 1,
        "VEGETABLE": 0
    })

feature_cols = sorted(
    [c for c in train_df.columns if c.startswith("f_")],
    key=lambda x: int(x.split("_")[1])
)

X_train = train_df[feature_cols].copy()
y_train = train_df[TARGET_COL].astype(int).copy()

# fallback class if a test image fails preprocessing
fallback_class = int(y_train.mode().iloc[0])

# --------------------------------------------------
# 3. TRAIN FINAL MODEL
# --------------------------------------------------
final_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf", ExtraTreesClassifier(**FINAL_MODEL_PARAMS))
])

final_model.fit(X_train, y_train)
joblib.dump(final_model, MODEL_OUT)

print("Final model trained and saved.")

# --------------------------------------------------
# 4. BUILD TEST FEATURES
# --------------------------------------------------
test_df, test_failures = build_feature_table(
    image_root=TEST_IMAGE_DIR,
    labels_path=None
)

test_df.to_csv(TEST_FEATURES_OUT, index=False)
test_failures.to_csv(TEST_FAILURES_OUT, index=False)

print(f"Test feature table shape: {test_df.shape}")
print(f"Test failures: {len(test_failures)}")

# --------------------------------------------------
# 5. PREDICT ON SUCCESSFUL TEST IMAGES
# --------------------------------------------------
if len(test_df) > 0:
    X_test = test_df[feature_cols].copy()
    test_pred = final_model.predict(X_test)
    test_prob = final_model.predict_proba(X_test)[:, 1]

    predictions_df = pd.DataFrame({
        "image_id": test_df["image_id"],
        "pred_is_fruit": test_pred.astype(int),
        "pred_probability_fruit": test_prob
    })

    predictions_df["pred_label"] = predictions_df["pred_is_fruit"].map({
        1: "fruit",
        0: "vegetable"
    })
else:
    predictions_df = pd.DataFrame(columns=[
        "image_id", "pred_is_fruit", "pred_probability_fruit", "pred_label"
    ])

# --------------------------------------------------
# 6. ADD FALLBACK PREDICTIONS FOR FAILED TEST IMAGES
# --------------------------------------------------
if len(test_failures) > 0:
    failed_pred_df = pd.DataFrame({
        "image_id": test_failures["image_id"],
        "pred_is_fruit": fallback_class,
        "pred_probability_fruit": float(y_train.mean()) if fallback_class == 1 else 1 - float(y_train.mean()),
        "pred_label": "fruit" if fallback_class == 1 else "vegetable"
    })

    predictions_df = pd.concat([predictions_df, failed_pred_df], ignore_index=True)

# sort by image_id for neatness
predictions_df = predictions_df.sort_values("image_id").reset_index(drop=True)
predictions_df.to_csv(PREDICTIONS_OUT, index=False)

print(f"Saved predictions to: {PREDICTIONS_OUT}")
print(predictions_df.head())