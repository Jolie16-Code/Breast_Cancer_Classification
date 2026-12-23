
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ==================================================
# 1. LOAD MODEL BUNDLE
# ==================================================

models = joblib.load("breast_cancer_models.pkl")

lr_model = models["logistic_regression"]
dt_model = models["decision_tree"]
rf_model = models["random_forest"]

scaler = models["scaler"]
feature_names = models["feature_names"]

sample_inputs = models["sample_inputs"]
sample_labels = models["sample_labels"]

feature_min = models["feature_min"]
feature_max = models["feature_max"]
feature_median = models["feature_median"]


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Breast Cancer Classifier",
    page_icon="🎗️",
    layout="wide"
)


# ==================================================
# 3. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #10121C;
    color: #F5F5F7;
}

header[data-testid="stHeader"] {
    background-color: #10121C;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #FFFFFF !important;
}

p, label {
    color: #D0D2DC;
}

/* Dropdown styling */

div[data-baseweb="select"] > div {
    background-color: #202332;
    border-color: #393D50;
    color: white;
}

/* White dropdown text and arrow */

div[data-baseweb="select"] div {
    color: #FFFFFF !important;
}

div[data-baseweb="select"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* Number input styling */

div[data-testid="stNumberInput"] input {
    background-color: #202332;
    color: white;
    border-color: #393D50;
}

/* Yellow slider styling */

div[data-testid="stSlider"] {
    color: #FFD43B;
}

div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: #FFD43B !important;
    border-color: #FFD43B !important;
}

div[data-testid="stSlider"] [data-testid="stSliderTrackFill"] {
    background-color: #FFD43B !important;
}

/* Expander styling */

div[data-testid="stExpander"] {
    background-color: #191D2B;
    border: 1px solid #34394C;
    border-radius: 12px;
}

/* Button styling */

.stButton > button {
    background-color: #E85D68;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.75rem 1.5rem;
    font-weight: 600;
    font-size: 18px;
}

.stButton > button:hover {
    background-color: #D94B58;
    color: white;
    border: none;
}

/* Metric styling */

div[data-testid="stMetric"] {
    background-color: #202332;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #34394C;
}

div[data-testid="stMetricLabel"] {
    color: #B8BBC8;
}

div[data-testid="stMetricValue"] {
    color: white;
}

hr {
    border-color: #34394C;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. APPLICATION HEADER
# ==================================================

st.markdown(
    """
    <div style="text-align:center; padding:15px 0 20px 0;">
        <h1 style="font-size:42px;">
            🎗️  AreolaDetect
        </h1>
        <p style="font-size:17px; color:#B8BBC8;">
            A Data-Driven Machine Learning Based Approach for Breast Cancer Detection
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 5. MODEL AND SAMPLE SELECTION
# ==================================================

st.subheader("Model & Sample Selection")

col1, col2 = st.columns(2)

with col1:

    model_choice = st.selectbox(
        "Select Classification Model",
        [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ],
        key="model_choice"
    )

with col2:

    sample_choice = st.selectbox(
        "Select Dataset Sample",
        ["Manual Input"] + list(sample_inputs.keys()),
        key="sample_choice"
    )


# ==================================================
# 6. SYNCHRONISE SLIDER AND NUMBER INPUT
# ==================================================

def update_number(feature):

    st.session_state[f"number_{feature}"] = (
        st.session_state[f"slider_{feature}"]
    )

    st.session_state.pop("prediction_result", None)


def update_slider(feature):

    st.session_state[f"slider_{feature}"] = (
        st.session_state[f"number_{feature}"]
    )

    st.session_state.pop("prediction_result", None)


# Load sample values whenever the selected sample changes

if st.session_state.get("_loaded_sample") != sample_choice:

    if sample_choice == "Manual Input":

        selected_sample = feature_median

    else:

        selected_sample = sample_inputs[sample_choice]

    for feature in feature_names:

        value = float(selected_sample[feature])

        st.session_state[f"slider_{feature}"] = value
        st.session_state[f"number_{feature}"] = value

    st.session_state["_loaded_sample"] = sample_choice

    st.session_state.pop("prediction_result", None)


# Clear old prediction when model changes

if st.session_state.get("_loaded_model") != model_choice:

    st.session_state["_loaded_model"] = model_choice

    st.session_state.pop("prediction_result", None)


st.divider()


# ==================================================
# 7. DIAGNOSTIC MEASUREMENTS
# ==================================================

st.subheader("Diagnostic Measurements")

st.caption(
    "Adjust the sliders or enter precise values manually. "
    "Both controls remain synchronised."
)


# Divide the 30 features into three groups

mean_features = [
    f for f in feature_names
    if not f.endswith("_se") and not f.endswith("_worst")
]

se_features = [
    f for f in feature_names
    if f.endswith("_se")
]

worst_features = [
    f for f in feature_names
    if f.endswith("_worst")
]


def display_features(features):

    for feature in features:

        minimum = float(feature_min[feature])
        maximum = float(feature_max[feature])

        if maximum <= minimum:
            maximum = minimum + 0.000001

        step = max((maximum - minimum) / 1000, 0.000001)

        label = feature.replace("_", " ").title()

        col1, col2 = st.columns([3, 1])

        with col1:

            st.slider(
                label,
                min_value=minimum,
                max_value=maximum,
                step=step,
                format="%.5f",
                key=f"slider_{feature}",
                on_change=update_number,
                args=(feature,)
            )

        with col2:

            st.number_input(
                "Value",
                min_value=minimum,
                max_value=maximum,
                step=step,
                format="%.5f",
                key=f"number_{feature}",
                on_change=update_slider,
                args=(feature,)
            )


# Section 1: Mean Features

with st.expander("01 | Mean Features", expanded=True):

    display_features(mean_features)


# Section 2: Standard Error Features

with st.expander("02 | Standard Error Features"):

    display_features(se_features)


# Section 3: Worst Features

with st.expander("03 | Worst Features"):

    display_features(worst_features)


# ==================================================
# 8. PREDICTION
# ==================================================

st.divider()

if st.button("Predict Diagnosis", use_container_width=True):

    input_values = {
        feature: st.session_state[f"number_{feature}"]
        for feature in feature_names
    }

    input_df = pd.DataFrame(
        [input_values],
        columns=feature_names
    )

    # Logistic Regression

    if model_choice == "Logistic Regression":

        input_scaled = scaler.transform(input_df)

        prediction = lr_model.predict(input_scaled)[0]

        probabilities = lr_model.predict_proba(
            input_scaled
        )[0]

    # Decision Tree

    elif model_choice == "Decision Tree":

        prediction = dt_model.predict(input_df)[0]

        probabilities = dt_model.predict_proba(
            input_df
        )[0]

    # Random Forest

    else:

        prediction = rf_model.predict(input_df)[0]

        probabilities = rf_model.predict_proba(
            input_df
        )[0]


    # Store results

    st.session_state["prediction_result"] = {
        "prediction": int(prediction),
        "probabilities": probabilities.tolist(),
        "model": model_choice,
        "sample": sample_choice
    }


# ==================================================
# 9. DISPLAY PREDICTION RESULTS
# ==================================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    prediction = result["prediction"]
    probabilities = result["probabilities"]

    predicted_label = (
        "Benign" if prediction == 0 else "Malignant"
    )

    st.divider()

    st.subheader("Prediction Result")

    st.caption(f"Model used: {result['model']}")

    if prediction == 0:

        st.markdown(
            """
            <div style="
                background:#173C30;
                border:1px solid #287A58;
                border-radius:12px;
                padding:22px;
                margin:10px 0;
            ">
                <p style="color:#83E6AE; margin:0;">
                    PREDICTED DIAGNOSIS
                </p>
                <h2 style="color:#FFFFFF; margin:5px 0;">
                    Benign
                </h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            """
            <div style="
                background:#45252E;
                border:1px solid #A94758;
                border-radius:12px;
                padding:22px;
                margin:10px 0;
            ">
                <p style="color:#FF9AA5; margin:0;">
                    PREDICTED DIAGNOSIS
                </p>
                <h2 style="color:#FFFFFF; margin:5px 0;">
                    Malignant
                </h2>
            </div>
            """,
            unsafe_allow_html=True
        )


    # Actual diagnosis comparison

    if result["sample"] != "Manual Input":

        actual_class = sample_labels[result["sample"]]

        actual_label = (
            "Benign" if actual_class == 0 else "Malignant"
        )

        col1, col2 = st.columns(2)

        col1.metric("Actual Diagnosis", actual_label)

        col2.metric("Predicted Diagnosis", predicted_label)

        if prediction == actual_class:

            st.success("Correct Prediction!")

        else:

            st.error("Incorrect Prediction")


    # ==================================================
    # 9A. DONUT PROBABILITY VISUALISATION
    # ==================================================

    st.subheader("Prediction Probabilities")

    col1, col2 = st.columns([1.2, 1])

    with col1:

        fig = go.Figure(data=[go.Pie(

            labels=["Benign", "Malignant"],

            values=[
                probabilities[0] * 100,
                probabilities[1] * 100
            ],

            hole=0.65,

            sort=False,

            direction="clockwise",

            marker=dict(
                colors=["#35B779", "#E85D68"],
                line=dict(
                    color="#10121C",
                    width=4
                )
            ),

            textinfo="none",

            hovertemplate=(
                "%{label}: %{value:.2f}%"
                "<extra></extra>"
            )

        )])

        fig.update_layout(

            height=330,

            showlegend=True,

            paper_bgcolor="#10121C",

            plot_bgcolor="#10121C",

            margin=dict(
                t=20,
                b=35,
                l=20,
                r=20
            ),

            legend=dict(
                orientation="h",
                y=-0.1,
                x=0.5,
                xanchor="center",
                font=dict(
                    color="white",
                    size=13
                )
            ),

            annotations=[dict(

                text=f"{probabilities[1] * 100:.1f}%",

                x=0.5,
                y=0.5,

                font=dict(
                    size=25,
                    color="white"
                ),

                showarrow=False

            )]

        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )


    with col2:

        st.markdown("<br>", unsafe_allow_html=True)

        st.metric(
            "Benign Probability",
            f"{probabilities[0] * 100:.2f}%"
        )

        st.metric(
            "Malignant Probability",
            f"{probabilities[1] * 100:.2f}%"
        )


# ==================================================
# 10. DISCLAIMER
# ==================================================

st.divider()

st.caption(
    "Disclaimer: This application is developed for "
    "educational and academic purposes only. "
    "It is not a substitute for professional medical diagnosis."
)
