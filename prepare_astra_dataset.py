import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


df = pd.read_csv(
    r"D:\ASTRA-AI\02_Dataset\cumulative_2026.12.18_01.33.31.csv",
    comment="#"
)

# Display dataset information
print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum().sort_values(ascending=False))

print("\nTarget Distribution:")
print(df["koi_disposition"].value_counts())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# ==========================================
# STEP 2: INITIAL DATASET CLEANING
# ==========================================

# Create a copy of the original dataset
df_clean = df.copy()

# Remove completely empty columns
df_clean = df_clean.dropna(axis=1, how="all")

# Select confirmed planets and false positives
df_clean = df_clean[
    df_clean["koi_disposition"].isin(
        ["CONFIRMED", "FALSE POSITIVE"]
    )
].copy()

# Define scientific features
features = [
    "koi_period",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_insol",
    "koi_model_snr",
    "koi_steff",
    "koi_slogg",
    "koi_srad"
]

# Create feature matrix
X = df_clean[features].copy()

# Create target variable
y = df_clean["koi_disposition"].map({
    "CONFIRMED": 1,
    "FALSE POSITIVE": 0
})

# Preserve host star IDs for group-based splitting
groups = df_clean["kepid"].copy()

# Display results
print("\nInitial ML Dataset")
print("Feature Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nClass Distribution:")
print(y.value_counts())

print("\nMissing Values in Selected Features:")
print(X.isnull().sum())

print("\nTarget Mapping:")
print("CONFIRMED = 1")
print("FALSE POSITIVE = 0")

# ==========================================
# STEP 3A: MISSING VALUE INVESTIGATION
# ==========================================

# Count missing values in each record
missing_per_row = X.isnull().sum(axis=1)

print("\nMissing Values Per Record:")
print(missing_per_row.value_counts().sort_index())

# Find records with missing values
incomplete_records = X[missing_per_row > 0]

print("\nTotal Incomplete Records:")
print(len(incomplete_records))

# Check whether all 259 records have missing values
# in the same scientific features
print("\nMissing Value Pattern:")
print(X.isnull().sum(axis=1).value_counts())

# Compare missingness across target classes
missing_analysis = X.isnull().groupby(y).sum()

print("\nMissing Values by Class:")
print(missing_analysis)

# Check missing values in koi_insol separately
print("\nInsolation Missing Values by Class:")
print(
    X["koi_insol"].isnull()
    .groupby(y)
    .sum()
)

# Select records with missing feature values
incomplete_df = df_clean.loc[X.isnull().any(axis=1)].copy()

print("\nIncomplete Records by Disposition:")
print(incomplete_df["koi_disposition"].value_counts())

print("\nDisposition Percentages:")
print(
    incomplete_df["koi_disposition"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nComparison of Complete and Incomplete Records:")

complete_df = df_clean.loc[~X.isnull().any(axis=1)].copy()

print("Complete records:", len(complete_df))
print("Incomplete records:", len(incomplete_df))

print("\nMedian Period:")
print("Complete:", complete_df["koi_period"].median())
print("Incomplete:", incomplete_df["koi_period"].median())

print("\nMedian Duration:")
print("Complete:", complete_df["koi_duration"].median())
print("Incomplete:", incomplete_df["koi_duration"].median())

# # Compare orbital periods
# plt.figure(figsize=(10, 5))

# plt.hist(
#     complete_df["koi_period"],
#     bins=50,
#     alpha=0.6,
#     label="Complete Records"
# )

# plt.hist(
#     incomplete_df["koi_period"],
#     bins=50,
#     alpha=0.6,
#     label="Incomplete Records"
# )

# plt.xlabel("Orbital Period (Days)")
# plt.ylabel("Number of Records")
# plt.title("ASTRA-AI: Orbital Period Distribution")
# plt.legend()
# plt.tight_layout()
# plt.show()


# # Compare transit durations
# plt.figure(figsize=(10, 5))

# plt.hist(
#     complete_df["koi_duration"],
#     bins=50,
#     alpha=0.6,
#     label="Complete Records"
# )

# plt.hist(
#     incomplete_df["koi_duration"],
#     bins=50,
#     alpha=0.6,
#     label="Incomplete Records"
# )

# plt.xlabel("Transit Duration (Hours)")
# plt.ylabel("Number of Records")
# plt.title("ASTRA-AI: Transit Duration Distribution")
# plt.legend()
# plt.tight_layout()
# plt.show()


# # Prepare positive values for logarithmic plotting
# period_complete = complete_df["koi_period"]
# period_incomplete = incomplete_df["koi_period"]

# duration_complete = complete_df["koi_duration"]
# duration_incomplete = incomplete_df["koi_duration"]


# # ---------------------------------
# # 1. Normalised Orbital Period Plot
# # ---------------------------------

# period_min = df_clean["koi_period"].min()
# period_max = df_clean["koi_period"].max()

# period_bins = np.logspace(
#     np.log10(period_min),
#     np.log10(period_max),
#     40
# )

# plt.figure(figsize=(10, 5))

# plt.hist(
#     period_complete,
#     bins=period_bins,
#     density=True,
#     alpha=0.6,
#     label="Complete Records"
# )

# plt.hist(
#     period_incomplete,
#     bins=period_bins,
#     density=True,
#     alpha=0.6,
#     label="Incomplete Records"
# )

# plt.xscale("log")
# plt.xlabel("Orbital Period (Days) - Log Scale")
# plt.ylabel("Probability Density")
# plt.title("ASTRA-AI: Normalised Orbital Period Distribution")
# plt.legend()
# plt.tight_layout()
# plt.show()


# # ---------------------------------
# # 2. Normalised Transit Duration Plot
# # ---------------------------------

# duration_min = df_clean["koi_duration"].min()
# duration_max = df_clean["koi_duration"].max()

# duration_bins = np.logspace(
#     np.log10(duration_min),
#     np.log10(duration_max),
#     40
# )

# plt.figure(figsize=(10, 5))

# plt.hist(
#     duration_complete,
#     bins=duration_bins,
#     density=True,
#     alpha=0.6,
#     label="Complete Records"
# )

# plt.hist(
#     duration_incomplete,
#     bins=duration_bins,
#     density=True,
#     alpha=0.6,
#     label="Incomplete Records"
# )

# plt.xscale("log")
# plt.xlabel("Transit Duration (Hours) - Log Scale")
# plt.ylabel("Probability Density")
# plt.title("ASTRA-AI: Normalised Transit Duration Distribution")
# plt.legend()
# plt.tight_layout()
# plt.show()


# Check repeated host stars
print("\nHost Star Analysis")

print(
    "Total records:",
    len(df_clean)
)

print(
    "Unique host stars:",
    df_clean["kepid"].nunique()
)

print(
    "Host stars with multiple records:",
    (df_clean["kepid"].value_counts() > 1).sum()
)

print(
    "\nRecords per host star:"
)

print(
    df_clean["kepid"]
    .value_counts()
    .value_counts()
    .sort_index()
)

# Define the feature matrix
X = df_clean[features].copy()

# Define target variable
y = df_clean["koi_disposition"].map({
    "CONFIRMED": 1,
    "FALSE POSITIVE": 0
})

# Define host-star groups
groups = df_clean["kepid"]

# Create group-based train/test splitter
gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

# Generate train/test indices
train_idx, test_idx = next(
    gss.split(X, y, groups=groups)
)

# Split features
X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()

# Split target
y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

# Split host-star identifiers
groups_train = groups.iloc[train_idx]
groups_test = groups.iloc[test_idx]


# Display results
print("\nGroup-Based Train/Test Split")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print(
    "Training host stars:",
    groups_train.nunique()
)

print(
    "Testing host stars:",
    groups_test.nunique()
)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

# Verify that no host star appears in both sets
overlap = set(groups_train) & set(groups_test)

print("\nHost Star Overlap:", len(overlap))

# Check incomplete records in training and testing sets

train_missing = X_train.isnull().any(axis=1)
test_missing = X_test.isnull().any(axis=1)

print("\nMissing Data Analysis After Splitting")

print("\nTraining Set:")
print("Total records:", len(X_train))
print("Incomplete records:", train_missing.sum())
print("Complete records:", (~train_missing).sum())

print("\nTesting Set:")
print("Total records:", len(X_test))
print("Incomplete records:", test_missing.sum())
print("Complete records:", (~test_missing).sum())


# Check missing records by target class

print("\nTraining Missing Records by Class:")
print(y_train[train_missing].value_counts())

print("\nTesting Missing Records by Class:")
print(y_test[test_missing].value_counts())


# Calculate missing percentages per feature

print("\nTraining Missing Percentages:")
print((X_train.isnull().mean() * 100).round(2))

print("\nTesting Missing Percentages:")
print((X_test.isnull().mean() * 100).round(2))

# =====================================
# EXPERIMENT A: COMPLETE-CASE DATASET
# =====================================

# Identify complete rows
train_complete_mask = X_train.notnull().all(axis=1)
test_complete_mask = X_test.notnull().all(axis=1)

# Remove incomplete records
X_train_A = X_train.loc[train_complete_mask].copy()
X_test_A = X_test.loc[test_complete_mask].copy()

y_train_A = y_train.loc[train_complete_mask].copy()
y_test_A = y_test.loc[test_complete_mask].copy()

print("\nEXPERIMENT A: COMPLETE-CASE")
print("Training records:", len(X_train_A))
print("Testing records:", len(X_test_A))


# =====================================
# EXPERIMENT B: MEDIAN IMPUTATION
# =====================================

imputer_B = SimpleImputer(strategy="median")

# Fit only on training data
X_train_B = pd.DataFrame(
    imputer_B.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

# Transform testing data using training medians
X_test_B = pd.DataFrame(
    imputer_B.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

print("\nEXPERIMENT B: MEDIAN IMPUTATION")
print("Training records:", len(X_train_B))
print("Testing records:", len(X_test_B))

print("\nRemaining missing values:")
print("Training:", X_train_B.isnull().sum().sum())
print("Testing:", X_test_B.isnull().sum().sum())


# =====================================
# EXPERIMENT C: IMPUTATION + INDICATORS
# =====================================

imputer_C = SimpleImputer(
    strategy="median",
    add_indicator=True
)

# Fit and transform training data
X_train_C_array = imputer_C.fit_transform(X_train)

# Transform testing data
X_test_C_array = imputer_C.transform(X_test)

# Get feature names, including missingness indicators
feature_names_C = imputer_C.get_feature_names_out()

X_train_C = pd.DataFrame(
    X_train_C_array,
    columns=feature_names_C,
    index=X_train.index
)

X_test_C = pd.DataFrame(
    X_test_C_array,
    columns=feature_names_C,
    index=X_test.index
)

print("\nEXPERIMENT C: IMPUTATION + INDICATORS")
print("Training records:", len(X_train_C))
print("Testing records:", len(X_test_C))
print("Total features:", X_train_C.shape[1])

print("\nFeature names:")
print(X_train_C.columns.tolist())

model_A = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

model_B = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

model_C = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

# =====================================
# TRAIN THE MODELS
# =====================================

model_A.fit(X_train_A, y_train_A)
model_B.fit(X_train_B, y_train)
model_C.fit(X_train_C, y_train)

print("All three Logistic Regression models trained successfully!")

def evaluate_model(model, X_test_data, y_test_data, name):

    predictions = model.predict(X_test_data)

    probabilities = model.predict_proba(
        X_test_data
    )[:, 1]

    print(f"\n{name}")
    print("=" * 45)

    print(
        "Accuracy:",
        round(accuracy_score(y_test_data, predictions), 4)
    )

    print(
        "Precision:",
        round(precision_score(y_test_data, predictions), 4)
    )

    print(
        "Recall:",
        round(recall_score(y_test_data, predictions), 4)
    )

    print(
        "F1 Score:",
        round(f1_score(y_test_data, predictions), 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_test_data, probabilities), 4)
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test_data,
            predictions,
            target_names=["FALSE POSITIVE", "CONFIRMED"]
        )
    )


# Evaluate all three models

evaluate_model(
    model_A,
    X_test_A,
    y_test_A,
    "MODEL A: COMPLETE CASE"
)

evaluate_model(
    model_B,
    X_test_B,
    y_test,
    "MODEL B: MEDIAN IMPUTATION"
)

evaluate_model(
    model_C,
    X_test_C,
    y_test,
    "MODEL C: IMPUTATION + INDICATORS"
)

# =====================================
# COMMON COMPLETE TEST DATA
# =====================================

common_X_test = X_test.loc[test_complete_mask].copy()
common_y_test = y_test.loc[test_complete_mask].copy()


# =====================================
# MODEL A: COMPLETE CASE
# =====================================

pred_A = model_A.predict(common_X_test)

prob_A = model_A.predict_proba(
    common_X_test
)[:, 1]


# =====================================
# MODEL B: MEDIAN IMPUTATION
# =====================================

pred_B = model_B.predict(common_X_test)

prob_B = model_B.predict_proba(
    common_X_test
)[:, 1]


# =====================================
# MODEL C: IMPUTATION + INDICATORS
# =====================================

# Apply the already-fitted imputer
common_X_test_C = imputer_C.transform(common_X_test)

# Convert to DataFrame with the correct feature names
common_X_test_C = pd.DataFrame(
    common_X_test_C,
    columns=imputer_C.get_feature_names_out(),
    index=common_X_test.index
)

pred_C = model_C.predict(common_X_test_C)

prob_C = model_C.predict_proba(
    common_X_test_C
)[:, 1]


# =====================================
# EVALUATION FUNCTION
# =====================================

def compare_model(name, y_true, predictions, probabilities):

    print(f"\n{name}")
    print("-" * 40)

    print(
        "Accuracy:",
        round(accuracy_score(y_true, predictions), 4)
    )

    print(
        "Precision:",
        round(precision_score(y_true, predictions), 4)
    )

    print(
        "Recall:",
        round(recall_score(y_true, predictions), 4)
    )

    print(
        "F1 Score:",
        round(f1_score(y_true, predictions), 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_true, probabilities), 4)
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))


# =====================================
# COMPARE ALL THREE MODELS
# =====================================

compare_model(
    "MODEL A: COMPLETE CASE",
    common_y_test,
    pred_A,
    prob_A
)

compare_model(
    "MODEL B: MEDIAN IMPUTATION",
    common_y_test,
    pred_B,
    prob_B
)

compare_model(
    "MODEL C: IMPUTATION + INDICATORS",
    common_y_test,
    pred_C,
    prob_C
)

# Model B: Median Imputation
pred_B_full = model_B.predict(X_test_B)
prob_B_full = model_B.predict_proba(X_test_B)[:, 1]

# Model C: Imputation + Missing Indicators
pred_C_full = model_C.predict(X_test_C)
prob_C_full = model_C.predict_proba(X_test_C)[:, 1]

# Evaluate both models
compare_model(
    "MODEL B: MEDIAN IMPUTATION - FULL TEST SET",
    y_test,
    pred_B_full,
    prob_B_full
)

compare_model(
    "MODEL C: IMPUTATION + INDICATORS - FULL TEST SET",
    y_test,
    pred_C_full,
    prob_C_full
)

# Extract the trained Logistic Regression classifier
classifier_C = model_C.named_steps["classifier"]

# Create coefficient DataFrame
coefficients_C = pd.DataFrame({
    "Feature": X_train_C.columns,
    "Coefficient": classifier_C.coef_[0]
})

# Calculate absolute coefficient magnitude
coefficients_C["Absolute_Coefficient"] = (
    coefficients_C["Coefficient"].abs()
)

# Sort by importance
coefficients_C = coefficients_C.sort_values(
    by="Absolute_Coefficient",
    ascending=False
)

print(coefficients_C)

#coefficient c

# plt.figure(figsize=(10, 8))

# plt.barh(
#     coefficients_C["Feature"],
#     coefficients_C["Coefficient"]
# )

# plt.xlabel("Logistic Regression Coefficient")
# plt.ylabel("Features")
# plt.title("Model C - Feature Coefficient Analysis")

# plt.axvline(x=0, color="black", linewidth=0.8)
# plt.gca().invert_yaxis()

# plt.tight_layout()
# plt.show()

# Identify incomplete test records
incomplete_mask = X_test.isna().any(axis=1)

# Identify complete test records
complete_mask = ~incomplete_mask

# Convert predictions into Series
pred_B_series = pd.Series(
    pred_B_full,
    index=X_test.index
)

pred_C_series = pd.Series(
    pred_C_full,
    index=X_test.index
)


def evaluate_subset(name, mask):

    actual = y_test.loc[mask]

    prediction_B = pred_B_series.loc[mask]
    prediction_C = pred_C_series.loc[mask]

    print(f"\n{name}")
    print("-" * 50)

    print("Total records:", len(actual))

    print("\nActual class distribution:")
    print(actual.value_counts())

    print("\nMODEL B")
    print("Correct predictions:",
          (actual == prediction_B).sum())

    print("Incorrect predictions:",
          (actual != prediction_B).sum())

    print("\nMODEL C")
    print("Correct predictions:",
          (actual == prediction_C).sum())

    print("Incorrect predictions:",
          (actual != prediction_C).sum())


evaluate_subset("INCOMPLETE TEST RECORDS", incomplete_mask)

evaluate_subset("COMPLETE TEST RECORDS", complete_mask)