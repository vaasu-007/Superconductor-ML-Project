import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Superconductor ML Dashboard",
    page_icon="⚛️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
h1 {
    color: #17365d;
}
h2, h3 {
    color: #24527a;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    return pd.read_csv("train.csv")

try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load train.csv: {e}")
    st.stop()

# ---------------- SIDEBAR NAVIGATION ----------------

st.sidebar.title("⚛️ Superconductor ML")
st.sidebar.caption("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Project Overview",
        "📊 Dataset Overview",
        "📈 Data Visualization",
        "🤖 Model Comparison",
        "⭐ Feature Importance",
        "🔮 Prediction"
    ]
)

# ---------------- HEADER ----------------

st.title("⚛️ Superconductor Critical Temperature Prediction")
st.caption("Machine Learning | Data Analysis | Model Evaluation")
st.divider()

# ---------------- PROJECT OVERVIEW ----------------

if page == "🏠 Project Overview":

    st.header("Welcome to the Superconductor ML Dashboard")

    st.write("""
    This project uses Machine Learning to predict the critical
    temperature of superconducting materials based on their
    physical and chemical properties.
    """)

    st.subheader("Dashboard Highlights")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Input Features", df.shape[1] - 1)
    col3.metric(
        "Maximum Critical Temperature",
        f"{df['critical_temp'].max():.2f} K"
    )

    st.divider()

    st.subheader("Machine Learning Algorithms")

    col1, col2 = st.columns(2)

    with col1:
        st.info("### Linear Regression\nA baseline regression algorithm.")

    with col2:
        st.success("### Random Forest Regression\nAn ensemble learning algorithm.")

    st.subheader("Project Objective")

    st.write("""
    - Analyze superconducting material properties.
    - Explore relationships between material features and critical temperature.
    - Train and evaluate regression models.
    - Compare model performance using evaluation metrics.
    """)


# ---------------- DATASET OVERVIEW ----------------

elif page == "📊 Dataset Overview":

    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{df.shape[0]:,}")
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Input Features", df.shape[1] - 1)
    col4.metric("Missing Values", int(df.isnull().sum().sum()))

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Statistical Summary")

    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Missing Values")

    missing = df.isnull().sum()
    st.dataframe(
        missing[missing > 0].rename("Missing Values"),
        use_container_width=True
    )


# ---------------- DATA VISUALIZATION ----------------

elif page == "📈 Data Visualization":

    st.header("Exploratory Data Analysis")

    st.subheader("1. Critical Temperature Distribution")

    fig1 = px.histogram(
        df,
        x="critical_temp",
        nbins=40,
        title="Distribution of Critical Temperature",
        labels={"critical_temp": "Critical Temperature (K)"}
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("2. Critical Temperature Boxplot")

    fig2 = px.box(
        df,
        y="critical_temp",
        title="Critical Temperature Boxplot"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("3. Feature vs Critical Temperature")

    feature = st.selectbox(
        "Select a feature",
        [col for col in df.columns if col != "critical_temp"]
    )

    fig3 = px.scatter(
        df,
        x=feature,
        y="critical_temp",
        opacity=0.5,
        title=f"{feature} vs Critical Temperature"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("4. Correlation Heatmap")

    selected_features = st.multiselect(
        "Select features for correlation analysis",
        df.columns.tolist(),
        default=[
            "mean_atomic_mass",
            "mean_atomic_radius",
            "mean_Density",
            "mean_ElectronAffinity",
            "mean_FusionHeat",
            "mean_ThermalConductivity",
            "mean_Valence",
            "critical_temp"
        ]
    )

    if len(selected_features) >= 2:

        corr = df[selected_features].corr()

        fig4 = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Feature Correlation Heatmap"
        )

        st.plotly_chart(fig4, use_container_width=True)

    else:
        st.warning("Select at least two features.")


# ---------------- MODEL COMPARISON ----------------

elif page == "🤖 Model Comparison":

    st.header("Machine Learning Model Comparison")

    results_file = "model_results.csv"

    if os.path.exists(results_file):

        results = pd.read_csv(results_file)

        st.subheader("Model Performance Results")

        st.dataframe(results, use_container_width=True)

        st.subheader("Model Performance Comparison")

        metric = st.selectbox(
            "Choose Evaluation Metric",
            ["R2 Score", "MAE", "MSE", "RMSE"]
        )

        if metric in results.columns:

            fig5 = px.bar(
                results,
                x=results.columns[0],
                y=metric,
                color=results.columns[0],
                title=f"Model Comparison - {metric}",
                text_auto=".4f"
            )

            st.plotly_chart(fig5, use_container_width=True)

        st.info("""
        Random Forest Regression performed better than Linear
        Regression on the held-out test dataset in our experiment.
        """)

    else:
        st.warning("model_results.csv was not found in the project folder.")


# ---------------- FEATURE IMPORTANCE ----------------

elif page == "⭐ Feature Importance":

    st.header("Feature Importance Analysis")

    if os.path.exists("feature_importance.png"):

        st.image(
            "feature_importance.png",
            caption="Top 15 Important Features from Random Forest",
            use_container_width=True
        )

        st.write("""
        Feature importance shows how useful different input features
        were to the trained Random Forest model.

        Higher importance indicates a greater contribution to the
        model's predictions. It does not necessarily imply causation.
        """)

    else:
        st.warning("feature_importance.png was not found.")


# ---------------- PREDICTION ----------------

elif page == "🔮 Prediction":

    st.header("Critical Temperature Prediction")

    st.info("""
    This section is reserved for predictions using the trained
    Random Forest model. The model must be loaded successfully
    before real predictions can be generated.
    """)

    st.write("""
    The prediction model uses 81 numerical material features
    to estimate critical temperature in Kelvin.
    """)

    st.warning("""
    Live prediction is not enabled yet. We will connect the
    trained model after checking its compatibility with your
    local Python environment.
    """)


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Superconductor Critical Temperature Prediction | "
    "Machine Learning Project"
)