
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="DAS Vessel Monitoring",
    page_icon="🌊",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PREPROCESS_DIR = os.path.join(OUTPUT_DIR, "preprocessed")
EVALUATION_DIR = os.path.join(OUTPUT_DIR, "evaluation")
VISUAL_DIR = os.path.join(OUTPUT_DIR, "visualizations")


# ==========================================================
# 2. CUSTOM DASHBOARD STYLE
# ==========================================================

st.markdown("""
<style>
    .stApp {
        background-color: #0b1220;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background-color: #111c30;
    }

    div[data-testid="stMetric"] {
        background: #16243a;
        border: 1px solid #263b59;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stMetric"] label {
        color: #a8bad2;
    }

    .main-title {
        font-size: 32px;
        font-weight: 750;
        color: #e7f3ff;
    }

    .sub-title {
        color: #9fb4cc;
        font-size: 14px;
    }

    .status-card {
        background: #16243a;
        border: 1px solid #263b59;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 10px;
    }

    .small-note {
        color: #9fb4cc;
        font-size: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. LOAD PROJECT DATA
# ==========================================================

@st.cache_data
def load_data():

    files = {
        "features": os.path.join(OUTPUT_DIR, "features.npy"),
        "labels": os.path.join(OUTPUT_DIR, "labels.npy"),
        "X_test": os.path.join(PREPROCESS_DIR, "X_test.npy"),
        "y_test": os.path.join(PREPROCESS_DIR, "y_test.npy"),
        "comparison": os.path.join(
            EVALUATION_DIR, "model_comparison.csv"
        ),
        "summary": os.path.join(
            EVALUATION_DIR, "evaluation_summary.json"
        )
    }

    missing = [
        name for name, path in files.items()
        if not os.path.exists(path)
    ]

    if missing:
        raise FileNotFoundError(
            "Missing project files: " + ", ".join(missing)
        )

    features = np.load(files["features"], mmap_mode="r")
    labels = np.load(files["labels"], mmap_mode="r")

    X_test = np.load(files["X_test"])
    y_test = np.load(files["y_test"])

    comparison = pd.read_csv(files["comparison"])

    with open(files["summary"], "r") as file:
        summary = json.load(file)

    if len(X_test) != len(y_test):
        raise ValueError("Test features and labels do not match.")

    if len(features) != len(labels):
        raise ValueError("Features and labels do not match.")

    if features.ndim != 2 or X_test.ndim != 2:
        raise ValueError("Feature arrays must be two-dimensional.")

    if X_test.shape[1] != features.shape[1]:
        raise ValueError("Training and test feature counts do not match.")

    return (
        features,
        labels,
        X_test,
        y_test,
        comparison,
        summary
    )


try:
    (
        features,
        labels,
        X_test,
        y_test,
        comparison,
        summary
    ) = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.info(
        "Run python main.py successfully before starting the dashboard."
    )
    st.stop()


# ==========================================================
# 4. CALCULATE DYNAMIC PREDICTIONS
# ==========================================================

best_band = int(summary["best_single_band"]) - 1

selected_bands = (
    np.array(summary["selected_five_bands"], dtype=int) - 1
)

single_threshold_original = float(
    summary["single_band_threshold"]
)

multi_threshold_original = float(
    summary["multi_band_threshold"]
)

single_scores = X_test[:, best_band]

multi_scores = np.mean(
    X_test[:, selected_bands],
    axis=1
)


# ==========================================================
# 5. SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.markdown("## 🌊 DAS MONITOR")

st.sidebar.caption(
    "North Sea | Zeebrugge, Belgium"
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard Overview",
        "Recorded Vessel Detection",
        "Frequency Explorer",
        "Model Performance",
        "Markov Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### DATA INFORMATION")
st.sidebar.write("Total observations:", f"{len(features):,}")
st.sidebar.write("Frequency bands:", features.shape[1])
st.sidebar.write("Test observations:", f"{len(y_test):,}")

st.sidebar.caption(
    "Data source: MARLINKS-NS DAS dataset"
)


# ==========================================================
# 6. HEADER
# ==========================================================

st.markdown(
    '<div class="main-title">🌊 DAS Vessel Proximity Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Distributed Acoustic Sensing | North Sea - Zeebrugge, Belgium'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================================
# 7. DASHBOARD OVERVIEW
# ==========================================================

if page == "Dashboard Overview":

    st.subheader("System Overview")

    total = len(labels)
    far_count = int(np.sum(labels == 0))
    nearby_count = int(np.sum(labels == 1))

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Observations", f"{total:,}")
    col2.metric("Frequency Bands", 200)
    col3.metric("Far Observations", f"{far_count:,}")
    col4.metric("Nearby Observations", f"{nearby_count:,}")

    st.markdown("### Vessel Proximity Distribution")

    distribution = pd.DataFrame({
        "Vessel State": ["Far", "Nearby"],
        "Observations": [far_count, nearby_count]
    }).set_index("Vessel State")

    st.bar_chart(distribution)

    st.markdown("### Detection Methods")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Single Frequency Method")
        st.metric("Selected Frequency Band", best_band + 1)
        st.metric(
            "Test Accuracy",
            f"{comparison.iloc[0]['Accuracy'] * 100:.2f}%"
        )
        st.metric(
            "Test F1 Score",
            f"{comparison.iloc[0]['F1_Score'] * 100:.2f}%"
        )

    with col2:
        st.markdown("#### Five Frequency Method")
        st.write(
            "Selected bands:",
            (selected_bands + 1).tolist()
        )
        st.metric(
            "Test Accuracy",
            f"{comparison.iloc[1]['Accuracy'] * 100:.2f}%"
        )
        st.metric(
            "Test Recall",
            f"{comparison.iloc[1]['Recall'] * 100:.2f}%"
        )

    st.info(
        "This dashboard uses recorded DAS observations and saved "
        "test results. It is an interactive dataset demonstration, "
        "not a live connection to an operating underwater cable."
    )


# ==========================================================
# 8. LIVE VESSEL MONITOR
# ==========================================================

elif page == "Recorded Vessel Detection":

    st.subheader("Recorded Vessel Detection")

    st.write(
        "Choose an observation from the held-out test dataset. "
        "The dashboard applies the saved thresholds to that recorded sample."
    )
    st.info(
        "This is a replay of recorded DAS data, not a live sensor feed."
    )

    observation_index = st.slider(
        "Select Test Observation",
        min_value=0,
        max_value=len(y_test) - 1,
        value=0,
        step=1
    )

    true_state = int(y_test[observation_index])

    single_score = float(single_scores[observation_index])
    multi_score = float(multi_scores[observation_index])

    single_prediction = int(
        single_score >= single_threshold_original
    )

    multi_prediction = int(
        multi_score >= multi_threshold_original
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Observation",
        f"{observation_index + 1:,}"
    )

    col2.metric(
        "Actual State",
        "Nearby" if true_state == 1 else "Far"
    )

    col3.metric(
        "Single Band Detection",
        "Nearby" if single_prediction == 1 else "Far"
    )

    st.markdown("### Detection Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.markdown("#### Single Frequency Band")

        st.write(f"Selected band: {best_band + 1}")
        st.write(f"Feature score: {single_score:.4f}")
        st.write(f"Threshold: {single_threshold_original:.4f}")

        if single_prediction == 1:
            st.error("DETECTED: NEARBY")
        else:
            st.success("DETECTED: FAR")

    with result_col2:

        st.markdown("#### Five Frequency Bands")

        st.write(
            "Selected bands:",
            (selected_bands + 1).tolist()
        )

        st.write(f"Combined score: {multi_score:.4f}")
        st.write(f"Threshold: {multi_threshold_original:.4f}")

        if multi_prediction == 1:
            st.error("DETECTED: NEARBY")
        else:
            st.success("DETECTED: FAR")

    st.markdown("### Prediction Verification")

    verification = pd.DataFrame({
        "Method": ["Single Band", "Five Bands"],
        "Prediction": [
            "Nearby" if single_prediction else "Far",
            "Nearby" if multi_prediction else "Far"
        ],
        "Actual State": [
            "Nearby" if true_state else "Far",
            "Nearby" if true_state else "Far"
        ],
        "Correct": [
            single_prediction == true_state,
            multi_prediction == true_state
        ]
    })

    st.dataframe(
        verification,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Observation index refers to the chronological held-out test set."
    )


# ==========================================================
# 9. FREQUENCY EXPLORER
# ==========================================================

elif page == "Frequency Explorer":

    st.subheader("DAS Frequency Feature Explorer")

    observation_index = st.slider(
        "Select Dataset Observation",
        min_value=0,
        max_value=len(features) - 1,
        value=0,
        key="frequency_observation"
    )

    band_values = np.asarray(
        features[observation_index, :],
        dtype=float
    )

    actual_label = int(labels[observation_index])

    col1, col2 = st.columns(2)
    col1.metric(
        "Actual Vessel State",
        "Nearby" if actual_label == 1 else "Far"
    )
    col2.metric(
        "Observation Number",
        f"{observation_index + 1:,}"
    )

    signal_df = pd.DataFrame({
        "Frequency Band": np.arange(1, len(band_values) + 1),
        "Feature Value": band_values
    })

    st.markdown("### Frequency Band Signal")
    st.line_chart(
        signal_df.set_index("Frequency Band"),
        height=380
    )

    selected_band = st.selectbox(
        "Inspect Individual Frequency Band",
        options=list(range(1, len(band_values) + 1)),
        index=best_band
    )

    band_index = selected_band - 1
    selected_value = float(band_values[band_index])
    far_mean = float(np.mean(features[labels == 0, band_index]))
    nearby_mean = float(np.mean(features[labels == 1, band_index]))

    st.markdown("### Selected Band Details")
    detail1, detail2, detail3 = st.columns(3)
    detail1.metric(f"Band {selected_band} value", f"{selected_value:.5f}")
    detail2.metric("Far class mean", f"{far_mean:.5f}")
    detail3.metric("Nearby class mean", f"{nearby_mean:.5f}")

    st.caption(
        "Class means are calculated across all labelled observations. "
        "They describe the dataset and are not predictions for this sample."
    )

    band_comparison = pd.DataFrame({
        "Class": ["Far mean", "Selected observation", "Nearby mean"],
        "Feature value": [far_mean, selected_value, nearby_mean]
    }).set_index("Class")

    st.markdown("### Observation Compared with Class Averages")
    st.bar_chart(band_comparison)

    st.markdown("### Detection Band Reference")
    st.write(
        f"Single-band detector uses Band {best_band + 1}. "
        f"The five-band detector uses Bands {(selected_bands + 1).tolist()}."
    )


# ==========================================================
# 10. MODEL PERFORMANCE
# ==========================================================

elif page == "Model Performance":

    st.subheader("Detection Model Performance")

    st.write(
        "Comparison of the single-frequency and five-frequency "
        "threshold-based detection methods on held-out test data."
    )

    display_metrics = [
        "Accuracy",
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC"
    ]

    performance = comparison[
        ["Model"] + display_metrics
    ].copy()

    for metric in display_metrics:
        performance[metric] = (
            performance[metric] * 100
        ).round(2)

    st.dataframe(
        performance,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Grouped Performance Comparison")

    import altair as alt

    chart_long = performance.melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score (%)"
    )

    grouped_chart = (
        alt.Chart(chart_long)
        .mark_bar()
        .encode(
            x=alt.X("Model:N", title="Detection method"),
            xOffset=alt.XOffset("Metric:N"),
            y=alt.Y("Score (%):Q", title="Score (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Metric:N", title="Metric"),
            tooltip=[
                alt.Tooltip("Model:N", title="Method"),
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("Score (%):Q", title="Score", format=".2f")
            ]
        )
        .properties(height=380)
    )
    st.altair_chart(grouped_chart, use_container_width=True)

    st.markdown("### Confusion Matrix")

    selected_method = st.selectbox(
        "Select Detection Method",
        ["Single Frequency Band", "Five Frequency Bands"]
    )

    if selected_method == "Single Frequency Band":
        predictions = (
            single_scores >= single_threshold_original
        ).astype(int)
    else:
        predictions = (
            multi_scores >= multi_threshold_original
        ).astype(int)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Far", "Nearby"]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(selected_method)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### ROC Curve Comparison")

    roc_path = os.path.join(
        EVALUATION_DIR,
        "roc_comparison.png"
    )

    if os.path.exists(roc_path):
        st.image(
            roc_path,
            caption="ROC curve comparison on test observations",
            use_container_width=True
        )


# ==========================================================
# 11. MARKOV ANALYSIS
# ==========================================================

elif page == "Markov Analysis":

    st.subheader("Vessel State Transition Analysis")

    matrix_path = os.path.join(
        OUTPUT_DIR,
        "markov_transition_matrix.csv"
    )

    heatmap_path = os.path.join(
        OUTPUT_DIR,
        "07_markov_transition_heatmap.png"
    )

    if os.path.exists(matrix_path):

        matrix = pd.read_csv(
            matrix_path,
            index_col=0
        )

        st.markdown("### Transition Probability Matrix")

        st.dataframe(
            matrix.style.format("{:.4f}"),
            use_container_width=True
        )

        st.markdown("### Transition Heatmap")

        if os.path.exists(heatmap_path):
            st.image(
                heatmap_path,
                use_container_width=True
            )

    else:
        st.warning(
            "Markov transition matrix not found. "
            "Run main.py to generate it."
        )

    timeline_path = os.path.join(
        OUTPUT_DIR,
        "08_vessel_state_timeline.png"
    )

    st.markdown("### Vessel State Timeline")

    if os.path.exists(timeline_path):
        st.image(
            timeline_path,
            use_container_width=True
        )

    st.info(
        "Markov analysis describes transitions between distance-derived "
        "Far and Nearby states. It is separate from the frequency-based "
        "test-set detection methods."
    )


# ==========================================================
# 12. FOOTER
# ==========================================================

st.divider()

st.caption(
    "Underwater Cable Vessel Proximity Detection | "
    "MARLINKS-NS DAS Dataset | Academic Project"
)
