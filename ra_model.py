import pandas as pd
import numpy as np
import joblib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

# 1. Set up directories

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results" / "machine_learning"
MODELS = ROOT / "models"

RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

# 2. Locate and load dataset

files = sorted(
    ROOT.rglob("The final data after screening.csv")
)

if not files:
    raise FileNotFoundError(
        "Screened NHANES dataset not found."
    )

data_path = files[0]

print("Dataset:", data_path)

df = pd.read_csv(data_path)

df.columns = df.columns.str.strip()

print("Dataset shape:", df.shape)

# 3. Define target and predictors

target = "RheumatoidArthritis"

numeric_features = [
    "Age",
    "BMI",
    "BRI",
    "CalorieConsumption",
    "ProteinConsumption",
    "CarbohydrateConsumption",
    "FatConsumption",
    "CaffeineConsumption",
    "FiberConsumption"
]

categorical_features = [
    "Gender",
    "Race",
    "EducationLevel",
    "MaritalStatus",
    "FamilyIncome",
    "PhysicalActivity",
    "SmokingStatus",
    "DrinkingStatus",
    "Hypertension",
    "Diabetes",
    "Hyperlipidemia"
]

features = numeric_features + categorical_features

X = df[features].copy()
y = df[target].astype(int)

print("\nTarget distribution:")
print(y.value_counts())

print("\nTarget percentages:")
print(y.value_counts(normalize=True) * 100)

# 4. Stratified training and testing split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 5. Preprocessing

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore"
        )
    )
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])

# 6. Define machine learning models

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

# 7. Cross-validation settings

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "ROC_AUC": "roc_auc",
    "AP": "average_precision",
    "Balanced_Accuracy": "balanced_accuracy"
}

results = []
trained_models = {}

# 8. Train and evaluate models

for name, model in models.items():

    print("\n" + "=" * 50)
    print("TRAINING:", name)
    print("=" * 50)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(
            y_test, probabilities
        ),
        "Average Precision": average_precision_score(
            y_test, probabilities
        ),
        "CV ROC AUC Mean": np.mean(
            cv_results["test_ROC_AUC"]
        ),
        "CV ROC AUC SD": np.std(
            cv_results["test_ROC_AUC"]
        ),
        "CV AP Mean": np.mean(
            cv_results["test_AP"]
        ),
        "CV AP SD": np.std(
            cv_results["test_AP"]
        )
    }

    results.append(metrics)
    trained_models[name] = pipeline

    for key, value in metrics.items():
        print(key, ":", value)

    # Confusion matrix

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    print("\nConfusion Matrix:")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No RA", "RA"]
    )

    display.plot(cmap="Blues")

    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        RESULTS / f"{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

# 9. Save model comparison

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "CV AP Mean",
    ascending=False
)

results_df.to_csv(
    RESULTS / "model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON:")
print(results_df.round(4).to_string(index=False))

# 10. ROC curves

plt.figure(figsize=(8, 6))

for name, pipeline in trained_models.items():

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    fpr, tpr, _ = roc_curve(
        y_test, probabilities
    )

    auc = roc_auc_score(
        y_test, probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="grey"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("RA Classification - ROC Curves")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS / "roc_curves.png",
    dpi=300
)

plt.close()

# 11. Precision-recall curves

plt.figure(figsize=(8, 6))

for name, pipeline in trained_models.items():

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    precision, recall, _ = precision_recall_curve(
        y_test, probabilities
    )

    ap = average_precision_score(
        y_test, probabilities
    )

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP = {ap:.3f})"
    )

plt.axhline(
    y=y_test.mean(),
    linestyle="--",
    color="grey",
    label="Prevalence baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("RA Classification - Precision Recall")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS / "precision_recall_curves.png",
    dpi=300
)

plt.close()

# 12. Model comparison graph

comparison = results_df.set_index("Model")[
    [
        "ROC AUC",
        "Average Precision",
        "Balanced Accuracy",
        "F1 Score"
    ]
]

comparison.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("RA Machine Learning Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    RESULTS / "model_comparison.png",
    dpi=300
)

plt.close()

# 13. Select best model using training CV

best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

joblib.dump(
    best_model,
    MODELS / "best_ra_model.pkl"
)

# Save input features for Streamlit

joblib.dump(
    features,
    MODELS / "model_features.pkl"
)

print("\n" + "=" * 50)
print("BEST MODEL:", best_name)
print("Model saved successfully.")
print("Results saved to:", RESULTS)
print("Machine learning analysis complete.")
print("=" * 50)
