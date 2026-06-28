# %%
"""
Binary cuisine classifier: y=1 (American) vs y=2 (Italian)
End-to-end, non-leaky OOF model selection + final refit + required output files.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# %%
SEED = 42
N_FOLDS = 5
np.random.seed(SEED)

TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
WEIGHTS_PATH = "weights-matrix.csv"

SUBMISSION_PATH = "submission_improved.csv"
TEST_CLASSIFIED_PATH = "test_classified_improved.csv"
CV_RESULTS_PATH = "cv_results_improved.csv"
OOF_PREDICTIONS_PATH = "oof_predictions_improved.csv"

# %%
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
wm_raw = pd.read_csv(WEIGHTS_PATH, header=None)

wm_labels = wm_raw.iloc[0, 1:].astype(int).tolist()
wm_body = wm_raw.iloc[1:, 1:].astype(float).values
label_to_idx = {label: i for i, label in enumerate(wm_labels)}

feat_cols = [c for c in train.columns if c != "y"]
assert "y" in train.columns, "train.csv must contain y"
assert len(feat_cols) == 40, f"Expected 40 feature columns, got {len(feat_cols)}"
assert all(c in test.columns for c in feat_cols), "test.csv is missing train feature columns"

test = test[feat_cols].copy()
y_train = train["y"].astype(int).values
assert set(np.unique(y_train)).issubset({1, 2}), "Training labels must be 1/2"

X_train_raw = train[feat_cols].astype(float).values
X_test_raw = test[feat_cols].astype(float).values

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Train class distribution:")
print(train["y"].value_counts().sort_index())

# %%
def clean_train_test(X_train, X_test):
    X_train = np.asarray(X_train, dtype=float).copy()
    X_test = np.asarray(X_test, dtype=float).copy()

    X_train[np.isinf(X_train)] = np.nan
    X_test[np.isinf(X_test)] = np.nan

    col_means = np.nanmean(X_train, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)

    tr_nan = np.where(np.isnan(X_train))
    te_nan = np.where(np.isnan(X_test))
    X_train[tr_nan] = col_means[tr_nan[1]]
    X_test[te_nan] = col_means[te_nan[1]]
    return X_train, X_test

X_train_raw, X_test_raw = clean_train_test(X_train_raw, X_test_raw)

# %%
ing_idx = {c: i for i, c in enumerate(feat_cols)}

ingredient_groups = {
    "italian_core": ["tomato", "garlic", "onion", "oil", "pasta", "cheese", "wine", "parsley", "veggies"],
    "american_sweet": ["sugar", "flour", "butter", "egg", "milk", "chocolate", "honey", "cream", "yeast"],
    "dairy": ["milk", "cream", "cheese", "butter"],
    "meat": ["red.meat", "white.meat"],
    "seafood": ["fish", "seafood"],
    "veg_all": ["onion", "garlic", "tomato", "potato", "mushrooms", "veggies", "legumes"],
    "spice_herb": ["paprika", "mustard", "turmeric", "ginger", "parsley", "chili", "pepper"],
    "grain_starch": ["cereals", "flour", "rice", "corn", "bread", "pasta", "potato"],
    "sweet": ["sugar", "chocolate", "honey", "fruits"],
    "acid_alcohol": ["vinegar", "wine"],
    "baking": ["flour", "yeast", "egg", "butter", "sugar", "milk"],
    "sauce_savory": ["oil", "salt", "water", "onion", "garlic", "tomato", "pepper"],
}
ingredient_groups = {
    name: [c for c in cols if c in ing_idx]
    for name, cols in ingredient_groups.items()
}


def engineer_features(X):
    eps = 1e-9
    X = np.asarray(X, dtype=float)
    binary = (X > 0).astype(float)

    row_total = X.sum(axis=1, keepdims=True)
    row_total_safe = row_total + eps
    prop = X / row_total_safe

    log_x = np.log1p(np.maximum(X, 0.0))
    sqrt_x = np.sqrt(np.maximum(X, 0.0))

    n_nonzero = binary.sum(axis=1, keepdims=True)
    max_val = X.max(axis=1, keepdims=True)
    min_positive = np.where(binary > 0, X, np.inf).min(axis=1, keepdims=True)
    min_positive = np.where(np.isinf(min_positive), 0.0, min_positive)
    row_mean = X.mean(axis=1, keepdims=True)
    mean_nonzero = np.where(n_nonzero > 0, row_total / (n_nonzero + eps), 0.0)
    row_std = X.std(axis=1, keepdims=True)

    entropy = -np.sum(np.where(prop > 0, prop * np.log(prop + eps), 0.0), axis=1, keepdims=True)
    entropy_norm = np.where(n_nonzero > 1, entropy / np.log(n_nonzero + eps), 0.0)
    hhi = np.sum(prop ** 2, axis=1, keepdims=True)

    sorted_prop = np.sort(prop, axis=1)[:, ::-1]
    top1 = sorted_prop[:, 0:1]
    top2 = sorted_prop[:, 1:2]
    top3 = sorted_prop[:, 2:3]
    top5 = sorted_prop[:, :5].sum(axis=1, keepdims=True)

    summaries = np.hstack([
        row_total,
        n_nonzero,
        max_val,
        min_positive,
        row_mean,
        mean_nonzero,
        row_std,
        max_val / row_total_safe,
        entropy,
        entropy_norm,
        hhi,
        top1,
        top2,
        top3,
        top1 - top2,
        top1 + top2,
        top5,
        (n_nonzero >= 3).astype(float),
        (n_nonzero >= 5).astype(float),
        (n_nonzero >= 8).astype(float),
        (n_nonzero >= 10).astype(float),
    ])

    group_features = []
    for _, cols in ingredient_groups.items():
        if not cols:
            continue
        j = [ing_idx[c] for c in cols]
        group_sum = X[:, j].sum(axis=1, keepdims=True)
        group_count = binary[:, j].sum(axis=1, keepdims=True)
        group_max = X[:, j].max(axis=1, keepdims=True)
        group_features.extend([
            group_sum,
            group_sum / row_total_safe,
            group_count,
            group_count / (len(j) + eps),
            group_max,
        ])

    def col(name):
        return X[:, [ing_idx[name]]] if name in ing_idx else np.zeros((X.shape[0], 1))

    def bcol(name):
        return binary[:, [ing_idx[name]]] if name in ing_idx else np.zeros((X.shape[0], 1))

    italian_score = (
        col("tomato") + col("garlic") + col("onion") + col("pasta")
        + col("cheese") + col("wine") + col("oil") + col("parsley")
    )
    sweet_baking_score = (
        col("sugar") + col("flour") + col("butter") + col("egg")
        + col("milk") + col("chocolate") + col("honey") + col("cream") + col("yeast")
    )
    savory_meat_score = col("red.meat") + col("white.meat") + col("onion") + col("garlic") + col("pepper")
    dairy_score = col("milk") + col("cream") + col("cheese") + col("butter")
    spice_score = col("paprika") + col("mustard") + col("turmeric") + col("ginger") + col("chili") + col("pepper") + col("parsley")

    interpretable = np.hstack([
        italian_score,
        sweet_baking_score,
        italian_score / (sweet_baking_score + eps),
        sweet_baking_score / (italian_score + eps),
        (italian_score - sweet_baking_score) / (italian_score + sweet_baking_score + eps),
        savory_meat_score,
        dairy_score,
        spice_score,
        bcol("tomato") * bcol("pasta"),
        bcol("tomato") * bcol("cheese"),
        bcol("garlic") * bcol("tomato"),
        bcol("sugar") * bcol("chocolate"),
        bcol("flour") * bcol("yeast"),
        bcol("butter") * bcol("sugar"),
        bcol("red.meat") * bcol("tomato"),
        bcol("fish") + bcol("seafood"),
    ])

    return np.hstack([X, binary, log_x, sqrt_x, prop, summaries] + group_features + [interpretable])

X_train = engineer_features(X_train_raw)
X_test = engineer_features(X_test_raw)
print("Engineered feature matrix:", X_train.shape)

# %%
def weighted_error(y_true, y_pred):
    y_true_idx = np.array([label_to_idx[int(v)] for v in y_true], dtype=int)
    y_pred_idx = np.array([label_to_idx[int(v)] for v in y_pred], dtype=int)
    return float(wm_body[y_pred_idx, y_true_idx].mean())


def labels_from_proba(proba_class2, threshold):
    return np.where(np.asarray(proba_class2) >= threshold, 2, 1)


def tune_threshold(proba_class2, y_true):
    proba_class2 = np.asarray(proba_class2, dtype=float)
    y_true = np.asarray(y_true, dtype=int)

    order = np.argsort(proba_class2)
    p_sorted = proba_class2[order]
    y_sorted = y_true[order]
    y_sorted_idx = np.array([label_to_idx[int(v)] for v in y_sorted], dtype=int)

    cost_pred_1 = wm_body[label_to_idx[1], y_sorted_idx]
    cost_pred_2 = wm_body[label_to_idx[2], y_sorted_idx]

    prefix_cost_1 = np.concatenate([[0.0], np.cumsum(cost_pred_1)])
    prefix_cost_2 = np.concatenate([[0.0], np.cumsum(cost_pred_2)])
    total_cost_2 = prefix_cost_2[-1]

    # Boundary i means first i sorted rows are predicted 1, remaining rows predicted 2.
    costs = prefix_cost_1 + (total_cost_2 - prefix_cost_2)
    boundaries = np.concatenate([
        [0],
        np.flatnonzero(np.diff(p_sorted) > 1e-15) + 1,
        [len(p_sorted)],
    ])

    best_boundary = int(boundaries[np.argmin(costs[boundaries])])
    best_error = float(costs[best_boundary] / len(y_true))

    if best_boundary == 0:
        best_threshold = float(p_sorted[0] - 1e-12)
    elif best_boundary == len(p_sorted):
        best_threshold = float(p_sorted[-1] + 1e-12)
    else:
        best_threshold = float((p_sorted[best_boundary - 1] + p_sorted[best_boundary]) / 2.0)

    return best_threshold, best_error


def proba_class2(model, X):
    probs = model.predict_proba(X)
    classes = list(getattr(model, "classes_", [1, 2]))
    return probs[:, classes.index(2)]

# %%
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def make_et(seed, criterion="gini"):
    return ExtraTreesClassifier(
        n_estimators=500,
        min_samples_leaf=1,
        criterion=criterion,
        max_features="sqrt",
        bootstrap=False,
        random_state=seed,
        n_jobs=1,
    )

model_specs = {
    "ExtraTrees_rich_leaf1_500_seed42": make_et(42, "gini"),
    "ExtraTrees_rich_leaf1_500_seed11": make_et(11, "gini"),
    "ExtraTrees_rich_leaf1_500_seed29": make_et(29, "gini"),
    "ExtraTrees_rich_leaf1_500_seed37": make_et(37, "gini"),
    "ExtraTrees_rich_leaf1_500_entropy_seed42": make_et(42, "entropy"),
    "SVC_rbf_scaled_C2": Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(C=2.0, gamma="scale", probability=True, random_state=SEED)),
    ]),
}

oof_probs = {}
cv_rows = []


def add_cv_row(name, proba, kind="single", members="", weights=""):
    threshold, err = tune_threshold(proba, y_train)
    pred = labels_from_proba(proba, threshold)
    n_errors = int(np.sum(pred != y_train))
    row = {
        "model": name,
        "kind": kind,
        "cv_weighted_error": err,
        "cv_error_rate": float(n_errors / len(y_train)),
        "cv_accuracy": float(1.0 - n_errors / len(y_train)),
        "threshold": threshold,
        "n_errors": n_errors,
        "members": members,
        "weights": weights,
    }
    cv_rows.append(row)
    print(f"{name:45s}  CV weighted err={err:.6f}  errors={n_errors:3d}  thresh={threshold:.6f}")
    return row


def get_oof_probs(model, X, y, cv):
    out = np.zeros(len(y), dtype=float)
    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y), start=1):
        m = clone(model)
        m.fit(X[tr_idx], y[tr_idx])
        out[va_idx] = proba_class2(m, X[va_idx])
    return out

print("\n── Cross-validation: base models ──")
for name, spec in model_specs.items():
    oof_probs[name] = get_oof_probs(spec, X_train, y_train, skf)
    add_cv_row(name, oof_probs[name])

# %%
def presence_keys(X):
    return [(row > 0).astype(np.uint8).tobytes() for row in X]


def fold_safe_lookup_oof_and_test(X_raw, X_test_raw, y, cv, alpha=2.0):
    train_keys = presence_keys(X_raw)
    test_keys = presence_keys(X_test_raw)
    oof = np.zeros(len(y), dtype=float)

    for tr_idx, va_idx in cv.split(X_raw, y):
        fold_prior = float(np.mean(y[tr_idx] == 2))
        stats = {}
        for i in tr_idx:
            cnt, pos = stats.get(train_keys[i], (0, 0))
            stats[train_keys[i]] = (cnt + 1, pos + int(y[i] == 2))

        for i in va_idx:
            stat = stats.get(train_keys[i])
            if stat is None:
                oof[i] = fold_prior
            else:
                cnt, pos = stat
                oof[i] = (pos + alpha * fold_prior) / (cnt + alpha)

    full_prior = float(np.mean(y == 2))
    full_stats = {}
    for i, key in enumerate(train_keys):
        cnt, pos = full_stats.get(key, (0, 0))
        full_stats[key] = (cnt + 1, pos + int(y[i] == 2))

    test_lookup = np.zeros(len(test_keys), dtype=float)
    for i, key in enumerate(test_keys):
        stat = full_stats.get(key)
        if stat is None:
            test_lookup[i] = full_prior
        else:
            cnt, pos = stat
            test_lookup[i] = (pos + alpha * full_prior) / (cnt + alpha)

    return oof, test_lookup

lookup_oof, lookup_test_proba = fold_safe_lookup_oof_and_test(
    X_train_raw, X_test_raw, y_train, skf, alpha=2.0
)
oof_probs["Lookup_presence_pattern_a2"] = lookup_oof
print("\n── Cross-validation: fold-safe lookup ──")
add_cv_row("Lookup_presence_pattern_a2", lookup_oof, kind="lookup")

# %%
def weighted_average_prob(names, weights=None):
    if weights is None:
        weights = np.ones(len(names), dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    mat = np.column_stack([oof_probs[n] for n in names])
    return mat @ weights

blend_specs = {
    "ET_gini_seed_average_11_29_37": (
        [
            "ExtraTrees_rich_leaf1_500_seed11",
            "ExtraTrees_rich_leaf1_500_seed29",
            "ExtraTrees_rich_leaf1_500_seed37",
        ],
        [1, 1, 1],
    ),
    "Blend_ET11_ET29_ET37_entropy_SVC": (
        [
            "ExtraTrees_rich_leaf1_500_seed11",
            "ExtraTrees_rich_leaf1_500_seed29",
            "ExtraTrees_rich_leaf1_500_seed37",
            "ExtraTrees_rich_leaf1_500_entropy_seed42",
            "SVC_rbf_scaled_C2",
        ],
        [1, 1, 1, 1, 1],
    ),
    "Blend_ET11_ET29_ET37_entropy_SVC_lookup": (
        [
            "ExtraTrees_rich_leaf1_500_seed11",
            "ExtraTrees_rich_leaf1_500_seed29",
            "ExtraTrees_rich_leaf1_500_seed37",
            "ExtraTrees_rich_leaf1_500_entropy_seed42",
            "SVC_rbf_scaled_C2",
            "Lookup_presence_pattern_a2",
        ],
        [1, 1, 1, 1, 1, 0.5],
    ),
}

print("\n── Cross-validation: compact blends ──")
for blend_name, (members, weights) in blend_specs.items():
    oof_probs[blend_name] = weighted_average_prob(members, weights)
    add_cv_row(
        blend_name,
        oof_probs[blend_name],
        kind="blend",
        members="|".join(members),
        weights="|".join(str(w) for w in weights),
    )

# %%
cv_df = pd.DataFrame(cv_rows).sort_values(
    ["cv_weighted_error", "n_errors", "kind", "model"], ascending=[True, True, True, True]
).reset_index(drop=True)

stated_baseline_error = 0.071875
best_row = cv_df.iloc[0].copy()
if best_row["cv_weighted_error"] > stated_baseline_error:
    fallback_name = "ExtraTrees_rich_leaf1_500_seed42"
    best_row = cv_df.loc[cv_df["model"] == fallback_name].iloc[0].copy()

best_name = str(best_row["model"])
best_threshold = float(best_row["threshold"])

print("\n══ CV Leaderboard ══")
print(cv_df.to_string(index=False))
print(f"\nSelected final method: {best_name}")
print(f"Selected OOF weighted error: {best_row['cv_weighted_error']:.6f}")
print(f"Selected threshold: {best_threshold:.6f}")

# %%
full_fit_cache = {}

def full_model_test_proba(name):
    if name == "Lookup_presence_pattern_a2":
        return lookup_test_proba

    if name not in full_fit_cache:
        model = clone(model_specs[name])
        model.fit(X_train, y_train)
        full_fit_cache[name] = model

    return proba_class2(full_fit_cache[name], X_test)


def test_proba_for_method(name):
    if name in model_specs or name == "Lookup_presence_pattern_a2":
        return full_model_test_proba(name)

    if name in blend_specs:
        members, weights = blend_specs[name]
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()
        mat = np.column_stack([full_model_test_proba(m) for m in members])
        return mat @ weights

    raise ValueError(f"Unknown selected method: {name}")

best_oof_proba = oof_probs[best_name]
best_oof_pred = labels_from_proba(best_oof_proba, best_threshold)

test_proba = test_proba_for_method(best_name)
y_pred = labels_from_proba(test_proba, best_threshold).astype(int)

assert len(y_pred) == 1734, f"Expected 1734 test predictions, got {len(y_pred)}"
assert set(np.unique(y_pred)).issubset({1, 2}), "Predicted labels must be only 1 or 2"

submission = pd.DataFrame({"y": y_pred})
assert list(submission.columns) == ["y"]
assert len(submission) == 1734
submission.to_csv(SUBMISSION_PATH, index=False)

test_classified = test.copy()
test_classified["proba_class2"] = test_proba
test_classified["y_pred"] = y_pred
test_classified.to_csv(TEST_CLASSIFIED_PATH, index=False)

cv_df.to_csv(CV_RESULTS_PATH, index=False)

oof_df = pd.DataFrame({
    "y_true": y_train,
    "oof_proba_class2": best_oof_proba,
    "oof_pred": best_oof_pred,
    "correct": (best_oof_pred == y_train).astype(int),
    "selected_model": best_name,
})
oof_df.to_csv(OOF_PREDICTIONS_PATH, index=False)

print("\nPredicted class distribution on test:")
print(submission["y"].value_counts().sort_index().to_string())

print("\nSaved files:")
for path in [SUBMISSION_PATH, TEST_CLASSIFIED_PATH, CV_RESULTS_PATH, OOF_PREDICTIONS_PATH]:
    print(f"  {path}")
