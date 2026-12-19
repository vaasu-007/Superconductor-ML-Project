import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import mysql.connector
import os
import re

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Superconductor ML Dashboard",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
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
""", unsafe_allow_html=True)


# ==================================================
# MYSQL DATABASE CONNECTION
# ==================================================

def load_data_from_mysql(host, user, password, database, table):

    connection = None
    cursor = None

    try:
        # Validate table name
        if not re.fullmatch(r"[A-Za-z0-9_]+", table):
            raise ValueError("Invalid MySQL table name.")

        connection = mysql.connector.connect(
            host=host,
            user=user,
            password=password,
            database=database
        )

        cursor = connection.cursor()

        cursor.execute(f"SELECT * FROM `{table}`")

        rows = cursor.fetchall()

        column_names = [
            column[0] for column in cursor.description
        ]

        dataset = pd.DataFrame(
            rows,
            columns=column_names
        )

        return dataset

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None and connection.is_connected():
            connection.close()


# ==================================================
# MYSQL SIDEBAR SETTINGS
# ==================================================

st.sidebar.markdown("## ⚛️ Superconductor ML")

st.sidebar.markdown("---")

st.sidebar.markdown("### 🗄️ MySQL Database")

mysql_host = st.sidebar.text_input(
    "MySQL Host",
    value="localhost"
)

mysql_user = st.sidebar.text_input(
    "MySQL Username",
    value="root"
)

mysql_password = st.sidebar.text_input(
    "MySQL Password",
    type="password"
)

mysql_database = st.sidebar.text_input(
    "Database Name",
    value="superconductor_db"
)

mysql_table = st.sidebar.text_input(
    "Table Name",
    value="superconductor_data"
)

if st.sidebar.button(
    "Connect to MySQL and Load Data",
    type="primary",
    use_container_width=True
):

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

            st.session_state.pop("mysql_dataset", None)

            st.sidebar.error("MySQL table is empty.")

        elif "critical_temp" not in database_df.columns:

            st.session_state.pop("mysql_dataset", None)

            st.sidebar.error(
                "The critical_temp column was not found."
            )

        else:

            st.session_state["mysql_dataset"] = database_df

            st.sidebar.success(
                f"Successfully loaded {len(database_df):,} records!"
            )

    except mysql.connector.Error as error:

        st.sidebar.error(f"MySQL Error: {error}")

    except Exception as error:

        st.sidebar.error(f"Error: {error}")


# Stop until MySQL connection is established

if "mysql_dataset" not in st.session_state:

    st.warning(
        "Please connect to your MySQL database using the sidebar."
    )

    st.info(
        "Database: superconductor_db | "
        "Table: superconductor_data"
    )

    st.stop()


# Dataset retrieved from MySQL

df = st.session_state["mysql_dataset"]


# ==================================================
# LOAD EXPORTED RANDOM FOREST MODEL
# ==================================================

@st.cache_resource
def load_exported_model():

    forest = np.load("forest_inference.npz")

    feature_names = np.load(
        "feature_names.npy",
        allow_pickle=True
    )

    return forest, feature_names


# ==================================================
# RANDOM FOREST PREDICTION FUNCTION
# ==================================================

def predict_temperature(sample, forest):

    predictions = []

    number_of_trees = len([
        key for key in forest.files
        if key.startswith("left_")
    ])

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


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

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

st.sidebar.info(
    "Machine Learning project for predicting "
    "the critical temperature of superconducting materials."
)


# ==================================================
# COMMON HEADER
# ==================================================

st.markdown("""
<div class="main-header">
    <h1>⚛️ Superconductor Critical Temperature Prediction</h1>
    <p>Machine Learning Dashboard | MySQL Database Integration | Regression Analysis</p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# PAGE 1: PROJECT OVERVIEW
# ==================================================

if page == "Project Overview":

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h3>About the Project</h3>
        This project uses Machine Learning techniques to predict
        the critical temperature of superconducting materials
        using their numerical material properties.
    </div>
    """, unsafe_allow_html=True)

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

        st.markdown("""
        <div class="info-card">
            <h4>Linear Regression</h4>
            A regression algorithm that models the relationship
            between input features and the target variable.
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <h4>Random Forest Regression</h4>
            An ensemble learning algorithm that combines
            predictions from multiple decision trees.
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# PAGE 2: DATASET OVERVIEW
# ==================================================

elif page == "Dataset Overview":

    st.markdown(
        '<div class="section-title">Dataset Overview</div>',
        unsafe_allow_html=True
    )

    total_records = len(df)

    total_columns = len(df.columns)

    missing_values = int(df.isnull().sum().sum())

    duplicates = int(df.duplicated().sum())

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

        st.write("**Dataset shape:**", df.shape)

        st.write("**Missing values:**", missing_values)

    st.markdown("### Statistical Summary")

    st.dataframe(
        df.describe().T,
        use_container_width=True
    )


# ==================================================
# PAGE 3: DATA VISUALIZATION
# ==================================================

elif page == "Data Visualization":

    st.markdown(
        '<div class="section-title">Data Visualization</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the distribution and relationships "
        "between superconducting material properties."
    )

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

    fig.update_layout(
        template="plotly_white",
        xaxis_title="Critical Temperature (K)",
        yaxis_title="Number of Materials"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("### Critical Temperature Boxplot")

    fig = px.box(
        df,
        y="critical_temp",
        title="Critical Temperature Boxplot",
        labels={
            "critical_temp": "Critical Temperature (K)"
        }
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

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

    selected_feature = st.selectbox(
        "Select a feature",
        available_features
    )

    fig = px.scatter(
        df,
        x=selected_feature,
        y="critical_temp",
        title=f"{selected_feature} vs Critical Temperature",
        labels={
            selected_feature: selected_feature,
            "critical_temp": "Critical Temperature (K)"
        },
        opacity=0.5
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("### Correlation Heatmap")

    correlation_features = (
        available_features + ["critical_temp"]
    )

    correlation = df[correlation_features].corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title="Correlation Between Selected Features"
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==================================================
# PAGE 4: MODEL COMPARISON
# ==================================================

elif page == "Model Comparison":

    st.markdown(
        '<div class="section-title">Model Comparison</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Performance comparison between Linear Regression "
        "and Random Forest Regression."
    )

    if os.path.exists("model_results.csv"):

        results = pd.read_csv("model_results.csv")

        st.markdown("### Model Performance Metrics")

        st.dataframe(
            results,
            use_container_width=True
        )

        # R2 score chart

        r2_column = None

        if "R2" in results.columns:

            r2_column = "R2"

        elif "R2 Score" in results.columns:

            r2_column = "R2 Score"

        if "Model" in results.columns and r2_column:

            st.markdown("### R² Score Comparison")

            fig = px.bar(
                results,
                x="Model",
                y=r2_column,
                title="R² Score Comparison",
                text_auto=".4f"
            )

            fig.update_layout(
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # MAE chart

        if (
            "Model" in results.columns
            and "MAE" in results.columns
        ):

            st.markdown("### MAE Comparison")

            fig = px.bar(
                results,
                x="Model",
                y="MAE",
                title="Mean Absolute Error Comparison",
                text_auto=".2f"
            )

            fig.update_layout(
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.success(
            "Random Forest Regression achieved better "
            "performance on the evaluated test dataset."
        )

    else:

        st.warning(
            "model_results.csv was not found in the project folder."
        )

    st.markdown("### Actual vs Predicted Values")

    if os.path.exists("actual_vs_predicted.png"):

        st.image(
            "actual_vs_predicted.png",
            use_container_width=True
        )

    else:

        st.info(
            "Actual vs Predicted graph is not available."
        )


# ==================================================
# PAGE 5: FEATURE IMPORTANCE
# ==================================================

elif page == "Feature Importance":

    st.markdown(
        '<div class="section-title">Feature Importance</div>',
        unsafe_allow_html=True
    )

    st.write("""
    Feature importance helps identify which material properties
    contribute most to the Random Forest model's predictions.
    """)

    if os.path.exists("feature_importance.png"):

        st.image(
            "feature_importance.png",
            use_container_width=True
        )

    else:

        st.warning(
            "Feature importance graph was not found."
        )

    st.markdown("### Important Note")

    st.info("""
    Feature importance represents the contribution of features
    within the trained Random Forest model. It does not establish
    a causal relationship between a material property and
    critical temperature.
    """)


# ==================================================
# PAGE 6: PREDICTION
# ==================================================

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

        st.success(
            "Random Forest prediction model loaded successfully."
        )

        st.markdown("### Enter Material Properties")

        st.info(
            "The input fields are initialized with the median "
            "values from the dataset. You can change them."
        )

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

            group_number = (start // group_size) + 1

            with st.expander(
                f"Material Properties - Group {group_number}",
                expanded=(group_number == 1)
            ):

                columns = st.columns(2)

                for index, feature in enumerate(group):

                    column = columns[index % 2]

                    median_value = float(
                        df[feature].median()
                    )

                    minimum_value = float(
                        df[feature].min()
                    )

                    maximum_value = float(
                        df[feature].max()
                    )

                    if minimum_value == maximum_value:

                        input_value = column.number_input(
                            feature,
                            value=median_value,
                            key=f"feature_{feature}"
                        )

                    else:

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

            st.markdown(
                f"""
                <div class="prediction-box">
                    <h3>Predicted Critical Temperature</h3>
                    <h1>{prediction:.2f} K</h1>
                    <p>
                        Estimated using the trained
                        Random Forest Regression model.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Predicted Temperature",
                f"{prediction:.2f} Kelvin"
            )

            st.caption(
                "This is a Machine Learning estimate, "
                "not an experimentally measured temperature."
            )

    except FileNotFoundError:

        st.error(
            "Model files are missing. Make sure these files "
            "are in the same folder as app.py:"
        )

        st.code(
            "forest_inference.npz\n"
            "feature_names.npy"
        )

    except Exception as error:

        st.error(
            f"Prediction error: {error}"
        )


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    <p>
        Superconductor Critical Temperature Prediction
        | Machine Learning Project
    </p>
    <p>
        Linear Regression • Random Forest Regression • Streamlit
    </p>
</div>
""", unsafe_allow_html=True)