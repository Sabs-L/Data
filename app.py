import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="RA Metabolic Health Simulator",
    page_icon="🧬",
    layout="centered"
)

ROOT = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    return joblib.load(
        ROOT / "models" / "best_ra_model.pkl"
    )

model = load_model()

preprocessor = model.named_steps["preprocessor"]

numeric = preprocessor.named_transformers_["numeric"]
categorical = preprocessor.named_transformers_["categorical"]

numeric_features = list(numeric.feature_names_in_)
categorical_features = list(categorical.feature_names_in_)

numeric_defaults = numeric.named_steps["imputer"].statistics_
category_defaults = categorical.named_steps["imputer"].statistics_
category_options = categorical.named_steps["encoder"].categories_

profile = {}

for feature, value in zip(
    numeric_features, numeric_defaults
):
    profile[feature] = float(value)

for feature, value in zip(
    categorical_features, category_defaults
):
    profile[feature] = value

# Navigation

st.sidebar.title("NeuroTech DevLab")

page = st.sidebar.radio(
    "Navigation",
    ["ML Simulator", "Research Findings", "About"]
)

# Simulator

if page == "ML Simulator":

    st.title("RA Metabolic Health Simulator")

    st.caption(
        "Interactive Machine Learning | NeuroTech DevLab"
    )

    st.write(
        "Explore how hypothetical metabolic "
        "characteristics influence the trained model."
    )

    st.divider()

    profile["Age"] = st.slider(
        "Age (years)",
        20, 85, 45
    )

    profile["BMI"] = st.slider(
        "Body Mass Index (BMI)",
        15.0, 50.0, 25.0,
        step=0.5
    )

    clinical_variables = {
        "Diabetes": "Diabetes status",
        "Hypertension": "Hypertension",
        "Hyperlipidemia": "Hyperlipidaemia"
    }

    for feature, label in clinical_variables.items():

        index = categorical_features.index(feature)

        options = list(category_options[index])

        default = profile[feature]

        profile[feature] = st.radio(
            label,
            options=options,
            index=options.index(default),
            horizontal=True
        )

    with st.expander("Advanced model variables"):

        for feature in numeric_features:

            if feature not in ["Age", "BMI"]:

                profile[feature] = st.number_input(
                    feature,
                    value=float(profile[feature])
                )

        for feature in categorical_features:

            if feature not in clinical_variables:

                index = categorical_features.index(feature)

                options = list(category_options[index])

                profile[feature] = st.selectbox(
                    feature,
                    options,
                    index=options.index(profile[feature])
                )

    # Actual machine learning calculation

    input_data = pd.DataFrame(
        [profile],
        columns=list(model.feature_names_in_)
    )

    positive_index = list(model.classes_).index(1)

    score = float(
        model.predict_proba(input_data)[0][positive_index]
    )

    st.divider()

    st.subheader("Logistic Regression Model")

    st.caption(
        "Live output from the trained NHANES model"
    )

    with st.container(border=True):

        st.metric(
            "RA Classification Score",
            f"{score:.3f} / 1.000"
        )

        st.progress(score)

        st.write("**Hypothetical participant profile**")

        st.write(
            f"Age: {profile['Age']} years"
        )

        st.write(
            f"BMI: {profile['BMI']}"
        )

        st.write(
            f"Diabetes: {profile['Diabetes']}"
        )

        st.write(
            f"Hypertension: {profile['Hypertension']}"
        )

        st.write(
            f"Hyperlipidaemia: {profile['Hyperlipidemia']}"
        )

    st.warning(
        "This is an uncalibrated machine learning "
        "classification score, not a personal "
        "probability of developing RA. Use hypothetical "
        "profiles only."
    )

    st.caption(
        "Unchanged variables use training-data defaults. "
        "Categorical values retain their dataset codes."
    )

# Research findings

elif page == "Research Findings":

    st.title("Research Findings")

    st.subheader("Statistical Analysis")

    for filename in [
        "survey_adjusted_odds_ratios.csv",
        "adjusted_odds_ratios.csv"
    ]:

        path = ROOT / "results" / filename

        if path.exists():

            st.write(
                filename.replace("_", " ").replace(".csv", "")
            )

            st.dataframe(pd.read_csv(path))

    st.divider()

    st.subheader("Machine Learning Results")

    ml = ROOT / "results" / "machine_learning"

    comparison = ml / "model_comparison.csv"

    if comparison.exists():

        st.dataframe(
            pd.read_csv(comparison)
        )

    graph = st.selectbox(
        "Select evaluation graph",
        [
            "roc_curves.png",
            "precision_recall_curves.png",
            "model_comparison.png",
            "logistic_regression_confusion_matrix.png",
            "random_forest_confusion_matrix.png",
            "gradient_boosting_confusion_matrix.png"
        ]
    )

    if (ml / graph).exists():

        st.image(str(ml / graph))

# About

elif page == "About":

    st.title("About the Research")

    st.write("""
    This project investigates the relationship
    between metabolic characteristics and
    rheumatoid arthritis using NHANES-derived data.

    Three machine learning models were trained:

    - Logistic Regression
    - Random Forest
    - Gradient Boosting

    Logistic Regression was selected based on
    cross-validated average precision.
    """)

    st.subheader("Model Performance")

    a, b = st.columns(2)

    a.metric("ROC-AUC", "0.778")
    b.metric("Recall", "72.29%")

    st.metric("Precision", "14.94%")

    st.subheader("Limitations")

    st.write("""
    - Class imbalance
    - Low classification precision
    - No external clinical validation
    - Cross-sectional data
    - Associations do not establish causation
    - Diabetes type is not explicitly identified
    - Model scores are not calibrated probabilities
    """)

st.divider()

st.caption(
    "NeuroTech DevLab | Research & Technology | 2026"
)
