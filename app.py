import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import mysql.connector
import re

from pathlib import Path
from textwrap import dedent


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Superconductor ML Dashboard",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
GRAPH_DIR = BASE_DIR / "graphs"

MODEL_RESULTS_FILE = BASE_DIR / "model_results.csv"


def find_file(filename, *folders):

    for folder in folders:

        path = folder / filename

        if path.exists():
            return path

    return None


FOREST_FILE = find_file(
    "forest_inference.npz",
    MODEL_DIR,
    BASE_DIR
)

FEATURE_NAMES_FILE = find_file(
    "feature_names.npy",
    MODEL_DIR,
    BASE_DIR
)


# =========================================================
# 3. HTML RENDERING HELPER
# =========================================================

def render_html(content):

    st.markdown(
        dedent(content).strip(),
        unsafe_allow_html=True
    )


# =========================================================
# 4. CUSTOM CSS
# =========================================================

render_html("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.main-header {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
}

.main-header h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
}

.main-header p {
    color: #d9eaf2;
    font-size: 16px;
}

.section-title {
    color: #102a43;
    font-size: 25px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e1e8ef;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

.info-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e1e8ef;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 20px;
    margin-top: 35px;
    border-top: 1px solid #dce4ec;
}

.prediction-box {
    background: #e8f5f5;
    border-left: 5px solid #168b8b;
    padding: 20px;
    border-radius: 10px;
    margin-top: 20px;
}

</style>
""")


# =========================================================
# 5. MYSQL DATABASE CONNECTION
# =========================================================

def load_data_from_mysql(
    host,
    user,
    password,
    database,
    table
):

    connection = None
    cursor = None

    try:

        if not re.fullmatch(r"[A-Za-z0-9_]+", table):

            raise ValueError("Invalid MySQL table name.")

        connection = mysql.connector.connect(
            host=host,
            user=user,
            password=password,
            database=database
        )

        cursor = connection.cursor()

        cursor.execute(
            f"SELECT * FROM `{table}`"
        )

        rows = cursor.fetchall()

        columns = [
            column[0]
            for column in cursor.description
        ]

        dataset = pd.DataFrame(
            rows,
            columns=columns
        )

        return dataset

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None and connection.is_connected():
            connection.close()


# =========================================================
# 6. SESSION STATE
# =========================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "mysql_dataset" not in st.session_state:
    st.session_state.mysql_dataset = None


# =========================================================
# 7. MYSQL LOGIN PAGE
# =========================================================

if not st.session_state.logged_in:

    render_html("""
    <div class="main-header">
        <h1>⚛️ Superconductor ML Dashboard</h1>
        <p>Machine Learning Based Critical Temperature Prediction</p>
    </div>
    """)

    st.markdown(
        '<div class="section-title">Database Login</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Connect to your MySQL database to access "
        "the Superconductor Machine Learning Dashboard."
    )

    st.markdown("### 🗄️ MySQL Database Credentials")

    with st.form("mysql_login_form"):

        mysql_host = st.text_input(
            "MySQL Host",
            value="localhost"
        )

        mysql_user = st.text_input(
            "MySQL Username",
            value="root"
        )

        mysql_password = st.text_input(
            "MySQL Password",
            type="password"
        )

        mysql_database = st.text_input(
            "Database Name",
            value="superconductor_db"
        )

        mysql_table = st.text_input(
            "Table Name",
            value="superconductor_data"
        )

        login_button = st.form_submit_button(
            "Login and Connect to MySQL",
            type="primary",
            use_container_width=True
        )

    if login_button:

        if not mysql_password:

            st.error("Please enter your MySQL password.")

        else:

            try:

                with st.spinner("Connecting to MySQL..."):

                    database_df = load_data_from_mysql(
                        mysql_host,
                        mysql_user,
                        mysql_password,
                        mysql_database,
                        mysql_table
                    )

                if database_df.empty:

                    st.error("The MySQL table is empty.")

                elif "critical_temp" not in database_df.columns:

                    st.error(
                        "The critical_temp column was not found."
                    )

                else:

                    for column in database_df.columns:

                        database_df[column] = pd.to_numeric(
                            database_df[column],
                            errors="coerce"
                        )

                    st.session_state.mysql_dataset = database_df

                    st.session_state.logged_in = True

                    st.rerun()

            except mysql.connector.Error as error:

                st.error(
                    f"MySQL Connection Error: {error}"
                )

            except Exception as error:

                st.error(
                    f"Error: {error}"
                )

    st.stop()


# =========================================================
# 8. LOAD CONNECTED DATABASE
# =========================================================

df = st.session_state.mysql_dataset

if df is None:

    st.session_state.logged_in = False

    st.rerun()


# =========================================================
# 9. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("## ⚛️ Superconductor ML")

st.sidebar.success("MySQL Connected")

st.sidebar.caption(
    f"Records loaded: {len(df):,}"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Dataset Overview",
        "Data Visualization",
        "Model Comparison",
        "Feature Importance",
        "Prediction"
    ]
)

st.sidebar.markdown("---")

if st.sidebar.button(
    "Logout",
    use_container_width=True
):

    st.session_state.logged_in = False

    st.session_state.mysql_dataset = None

    st.rerun()

st.sidebar.info(
    "Machine Learning project for predicting "
    "the critical temperature of superconducting materials."
)


# =========================================================
# 10. COMMON HEADER
# =========================================================

render_html("""
<div class="main-header">
    <h1>⚛️ Superconductor Critical Temperature Prediction</h1>
    <p>
        Machine Learning Dashboard |
        MySQL Database Integration |
        Regression Analysis
    </p>
</div>
""")


# =========================================================
# 11. LOAD RANDOM FOREST MODEL
# =========================================================

@st.cache_resource
def load_exported_model():

    if FOREST_FILE is None:

        raise FileNotFoundError(
            "forest_inference.npz was not found."
        )

    if FEATURE_NAMES_FILE is None:

        raise FileNotFoundError(
            "feature_names.npy was not found."
        )

    forest = np.load(FOREST_FILE)

    feature_names = np.load(
        FEATURE_NAMES_FILE,
        allow_pickle=True
    )

    return forest, feature_names


# =========================================================
# 12. RANDOM FOREST PREDICTION FUNCTION
# =========================================================

def predict_temperature(sample, forest):

    predictions = []

    number_of_trees = sum(
        key.startswith("left_")
        for key in forest.files
    )

    for i in range(number_of_trees):

        left = forest[f"left_{i}"]

        right = forest[f"right_{i}"]

        feature = forest[f"feature_{i}"]

        threshold = forest[f"threshold_{i}"]

        value = forest[f"value_{i}"]

        node = 0

        while left[node] != -1:

            feature_index = feature[node]

            if sample[feature_index] <= threshold[node]:

                node = left[node]

            else:

                node = right[node]

        predictions.append(value[node])

    return float(np.mean(predictions))


# =========================================================
# PAGE 1: PROJECT OVERVIEW
# =========================================================

if page == "Project Overview":

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True
    )

    render_html("""
    <div class="info-card">
        <h3>About the Project</h3>
        <p>
        This project uses Machine Learning techniques to predict
        the critical temperature of superconducting materials
        using their numerical material properties.
        </p>
    </div>
    """)

    st.markdown("### What is Superconductivity?")

    st.write("""
    Superconductivity is a physical phenomenon in which certain
    materials exhibit zero electrical resistance below a specific
    temperature known as the critical temperature.
    """)

    st.markdown("### Project Objectives")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        - Explore the superconductors dataset.
        - Understand material properties.
        - Perform data visualization.
        - Prepare data for Machine Learning.
        """)

    with col2:

        st.markdown("""
        - Train regression models.
        - Compare model performance.
        - Identify important features.
        - Predict critical temperature.
        """)

    st.markdown("### Machine Learning Algorithms")

    col1, col2 = st.columns(2)

    with col1:

        render_html("""
        <div class="info-card">
            <h4>Linear Regression</h4>
            <p>
            A regression algorithm that models the relationship
            between input features and the target variable.
            </p>
        </div>
        """)

    with col2:

        render_html("""
        <div class="info-card">
            <h4>Random Forest Regression</h4>
            <p>
            An ensemble learning algorithm that combines
            predictions from multiple decision trees.
            </p>
        </div>
        """)


# =========================================================
# PAGE 2: DATASET OVERVIEW
# =========================================================

elif page == "Dataset Overview":

    st.markdown(
        '<div class="section-title">Dataset Overview</div>',
        unsafe_allow_html=True
    )

    total_records = len(df)

    total_columns = len(df.columns)

    missing_values = int(
        df.isnull().sum().sum()
    )

    duplicates = int(
        df.duplicated().sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")

    col2.metric("Total Columns", total_columns)

    col3.metric("Missing Values", missing_values)

    col4.metric("Duplicate Rows", duplicates)

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.markdown("### Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            "**Number of input features:**",
            total_columns - 1
        )

        st.write(
            "**Target variable:** `critical_temp`"
        )

    with col2:

        st.write(
            "**Dataset shape:**",
            df.shape
        )

        st.write(
            "**Missing values:**",
            missing_values
        )

    st.markdown("### Statistical Summary")

    st.dataframe(
        df.describe().T,
        use_container_width=True
    )


# =========================================================
# PAGE 3: DATA VISUALIZATION
# =========================================================

elif page == "Data Visualization":

    st.markdown(
        '<div class="section-title">Data Visualization</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the distribution and relationships "
        "between superconducting material properties."
    )

    # Critical temperature histogram

    st.markdown("### Critical Temperature Distribution")

    fig = px.histogram(
        df,
        x="critical_temp",
        nbins=50,
        title="Distribution of Critical Temperature",
        labels={
            "critical_temp": "Critical Temperature (K)"
        }
    )

    fig.update_layout(template="plotly_white")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Boxplot

    st.markdown("### Critical Temperature Boxplot")

    fig = px.box(
        df,
        y="critical_temp",
        title="Critical Temperature Boxplot",
        labels={
            "critical_temp": "Critical Temperature (K)"
        }
    )

    fig.update_layout(template="plotly_white")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Scatter plot

    st.markdown("### Feature Relationship")

    available_features = [
        "mean_atomic_mass",
        "mean_atomic_radius",
        "mean_Density",
        "mean_ElectronAffinity",
        "mean_FusionHeat",
        "mean_ThermalConductivity",
        "mean_Valence"
    ]

    available_features = [
        feature
        for feature in available_features
        if feature in df.columns
    ]

    if available_features:

        selected_feature = st.selectbox(
            "Select a feature",
            available_features
        )

        fig = px.scatter(
            df,
            x=selected_feature,
            y="critical_temp",
            title=f"{selected_feature} vs Critical Temperature",
            opacity=0.5
        )

        fig.update_layout(template="plotly_white")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Correlation heatmap

    st.markdown("### Correlation Heatmap")

    correlation_features = (
        available_features + ["critical_temp"]
    )

    correlation = df[
        correlation_features
    ].corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title="Correlation Between Selected Features"
    )

    fig.update_layout(template="plotly_white")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Saved graphs

    st.markdown("### Additional Visualizations")

    saved_graphs = [
        (
            "atomic_mass_vs_temperature.png",
            "Atomic Mass vs Critical Temperature"
        ),
        (
            "critical_temperature_distribution.png",
            "Critical Temperature Distribution"
        ),
        (
            "critical_temperature_boxplot.png",
            "Critical Temperature Boxplot"
        ),
        (
            "correlation_heatmap.png",
            "Correlation Heatmap"
        )
    ]

    for filename, caption in saved_graphs:

        graph_path = GRAPH_DIR / filename

        if graph_path.exists():

            st.image(
                str(graph_path),
                caption=caption,
                use_container_width=True
            )


# =========================================================
# PAGE 4: MODEL COMPARISON
# =========================================================

elif page == "Model Comparison":

    st.markdown(
        '<div class="section-title">Model Comparison</div>',
        unsafe_allow_html=True
    )

    st.write("""
    Compare Linear Regression and Random Forest Regression
    using evaluation metrics and graphical visualizations.
    """)

    if MODEL_RESULTS_FILE.exists():

        results = pd.read_csv(MODEL_RESULTS_FILE)

        st.markdown("### Model Performance Metrics")

        st.dataframe(
            results,
            use_container_width=True
        )

        model_column = next(
            (
                column
                for column in results.columns
                if column.lower() in [
                    "model",
                    "algorithm",
                    "model_name"
                ]
            ),
            None
        )

        metric_columns = {}

        for column in results.columns:

            normalized = (
                column.lower()
                .replace(" ", "")
                .replace("_", "")
            )

            if normalized == "mae":
                metric_columns["MAE"] = column

            elif normalized == "mse":
                metric_columns["MSE"] = column

            elif normalized == "rmse":
                metric_columns["RMSE"] = column

            elif normalized in ["r2", "r2score"]:
                metric_columns["R² Score"] = column

        if model_column:

            st.markdown("### Evaluation Metric Comparison")

            chart_metrics = [
                ("MAE", "Lower is better"),
                ("MSE", "Lower is better"),
                ("RMSE", "Lower is better"),
                ("R² Score", "Higher is better")
            ]

            for start in range(0, len(chart_metrics), 2):

                chart_col1, chart_col2 = st.columns(2)

                current_metrics = chart_metrics[start:start + 2]

                for position, (metric, explanation) in enumerate(
                    current_metrics
                ):

                    metric_column = metric_columns.get(metric)

                    if metric_column is None:
                        continue

                    chart = px.bar(
                        results,
                        x=model_column,
                        y=metric_column,
                        color=model_column,
                        text_auto=".4f",
                        title=f"{metric} Comparison"
                    )

                    chart.update_layout(
                        template="plotly_white",
                        showlegend=False,
                        yaxis_title=metric
                    )

                    target_column = (
                        chart_col1
                        if position == 0
                        else chart_col2
                    )

                    target_column.plotly_chart(
                        chart,
                        use_container_width=True
                    )

                    target_column.caption(explanation)

            # Best model

            if "R² Score" in metric_columns:

                r2_column = metric_columns["R² Score"]

                valid_results = results.dropna(
                    subset=[r2_column]
                )

                if not valid_results.empty:

                    best_model = valid_results.loc[
                        valid_results[r2_column].idxmax()
                    ]

                    st.success(
                        f"Best model based on R² Score: "
                        f"{best_model[model_column]}"
                    )

        else:

            st.warning(
                "A model name column was not found in model_results.csv."
            )

    else:

        st.warning(
            "model_results.csv was not found."
        )

    # Overall model comparison graph

    st.markdown("### Overall Model Comparison Graph")

    if (GRAPH_DIR / "model_comparison.png").exists():

        st.image(
            str(GRAPH_DIR / "model_comparison.png"),
            caption="Linear Regression vs Random Forest Regression",
            use_container_width=True
        )

    else:

        st.warning(
            "model_comparison.png was not found."
        )

    # Actual vs predicted

    st.markdown("### Actual vs Predicted Values")

    if (GRAPH_DIR / "actual_vs_predicted.png").exists():

        st.image(
            str(GRAPH_DIR / "actual_vs_predicted.png"),
            caption="Actual Values vs Random Forest Predicted Values",
            use_container_width=True
        )

    else:

        st.warning(
            "actual_vs_predicted.png was not found."
        )

    st.info("""
    A higher R² score and lower MAE, MSE and RMSE
    indicate better model performance.
    """)


# =========================================================
# PAGE 5: FEATURE IMPORTANCE
# =========================================================

elif page == "Feature Importance":

    st.markdown(
        '<div class="section-title">Feature Importance</div>',
        unsafe_allow_html=True
    )

    st.write("""
    Feature importance helps identify which material properties
    contribute most to the Random Forest model's predictions.
    """)

    if FEATURE_IMPORTANCE_GRAPH.exists():

        st.image(
            str(FEATURE_IMPORTANCE_GRAPH),
            caption="Top Important Features in Random Forest Regression",
            use_container_width=True
        )

    else:

        st.warning(
            "feature_importance.png was not found."
        )

    st.markdown("### Important Note")

    st.info("""
    Feature importance represents the contribution of features
    within the trained Random Forest model. It does not establish
    a causal relationship between a material property and
    critical temperature.
    """)


# =========================================================
# PAGE 6: PREDICTION
# =========================================================

elif page == "Prediction":

    st.markdown(
        '<div class="section-title">Predict Critical Temperature</div>',
        unsafe_allow_html=True
    )

    st.write("""
    Enter the material properties below to estimate the
    critical temperature using the trained Random Forest model.
    """)

    try:

        forest, feature_names = load_exported_model()

        feature_names = list(feature_names)

        if len(feature_names) != 81:

            st.error(
                "The model should contain 81 input features."
            )

            st.stop()

        st.success(
            "Random Forest prediction model loaded successfully."
        )

        st.markdown("### Enter Material Properties")

        st.info("""
        The input fields are initialized with the median
        values from the MySQL dataset. You can change them.
        """)

        sample = []

        group_size = 10

        for start in range(
            0,
            len(feature_names),
            group_size
        ):

            group = feature_names[
                start:start + group_size
            ]

            group_number = (
                start // group_size
            ) + 1

            with st.expander(
                f"Material Properties - Group {group_number}",
                expanded=(group_number == 1)
            ):

                columns = st.columns(2)

                for index, feature in enumerate(group):

                    column = columns[index % 2]

                    if feature not in df.columns:

                        st.error(
                            f"Feature {feature} is missing "
                            "from the MySQL dataset."
                        )

                        st.stop()

                    median_value = float(
                        df[feature].median()
                    )

                    minimum_value = float(
                        df[feature].min()
                    )

                    maximum_value = float(
                        df[feature].max()
                    )

                    if not np.isfinite(median_value):

                        median_value = 0.0

                    if not np.isfinite(minimum_value):

                        minimum_value = median_value

                    if not np.isfinite(maximum_value):

                        maximum_value = median_value

                    if minimum_value > maximum_value:

                        minimum_value, maximum_value = (
                            maximum_value,
                            minimum_value
                        )

                    if minimum_value == maximum_value:

                        input_value = column.number_input(
                            feature,
                            value=median_value,
                            key=f"feature_{feature}"
                        )

                    else:

                        median_value = min(
                            max(median_value, minimum_value),
                            maximum_value
                        )

                        input_value = column.number_input(
                            feature,
                            min_value=minimum_value,
                            max_value=maximum_value,
                            value=median_value,
                            key=f"feature_{feature}"
                        )

                    sample.append(input_value)

        st.markdown("---")

        if st.button(
            "Predict Critical Temperature",
            type="primary",
            use_container_width=True
        ):

            input_array = np.array(
                sample,
                dtype=float
            )

            prediction = predict_temperature(
                input_array,
                forest
            )

            render_html(f"""
            <div class="prediction-box">
                <h3>Predicted Critical Temperature</h3>
                <h1>{prediction:.2f} K</h1>
                <p>
                Estimated using the trained
                Random Forest Regression model.
                </p>
            </div>
            """)

            st.metric(
                "Predicted Temperature",
                f"{prediction:.2f} Kelvin"
            )

            st.caption("""
            This is a Machine Learning estimate,
            not an experimentally measured temperature.
            """)

    except FileNotFoundError as error:

        st.error(
            f"Model file error: {error}"
        )

        st.info("""
        Check that these files are available:

        - models/feature_names.npy
        - forest_inference.npz or models/forest_inference.npz
        """)

    except Exception as error:

        st.error(
            f"Prediction error: {error}"
        )


# =========================================================
# 13. FOOTER
# =========================================================

render_html("""
<div class="footer">
    <p>
        Superconductor Critical Temperature Prediction
        | Machine Learning Project
    </p>
    <p>
        Linear Regression • Random Forest Regression •
        MySQL • Streamlit
    </p>
</div>
""")