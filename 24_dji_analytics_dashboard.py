import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="DJI Drone Analytics",
    page_icon="🚁",
    layout="wide"
)

# -----------------------------------
# DATA DIRECTORY
# -----------------------------------

BASE_DIR = Path(__file__).parent

DATA_DIR = BASE_DIR / "dji_analysis"
MODEL_DIR = BASE_DIR / "results"


# -----------------------------------
# DATA LOADING FUNCTION
# -----------------------------------

@st.cache_data
def load_data():

    sentiment = pd.read_csv(
        DATA_DIR / "dji_sentiment_summary.csv"
    )

    complaints = pd.read_csv(
        DATA_DIR / "dji_complaint_analysis.csv"
    )

    recommendations = pd.read_csv(
        DATA_DIR / "dji_improvement_recommendations.csv"
    )

    products = pd.read_csv(
        DATA_DIR / "dji_product_review_summary.csv"
    )

    negative_reviews = pd.read_csv(
        DATA_DIR / "dji_negative_reviews.csv"
    )

    return (
        sentiment,
        complaints,
        recommendations,
        products,
        negative_reviews
    )


# -----------------------------------
# MACHINE LEARNING MODEL LOADING
# -----------------------------------

@st.cache_resource
def load_models():

    binary_model = joblib.load(
        MODEL_DIR / "binary_model.pkl"
    )

    severity_model = joblib.load(
        MODEL_DIR / "severity_svm_model.pkl"
    )

    return binary_model, severity_model


# -----------------------------------
# LOAD DATA AND MODELS
# -----------------------------------

try:

    (
        sentiment,
        complaints,
        recommendations,
        products,
        negative_reviews
    ) = load_data()

    binary_model, severity_model = load_models()

except Exception as error:

    st.error(
        f"Unable to load dashboard resources: {error}"
    )

    st.stop()


# -----------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------

st.sidebar.title("🚁 DJI Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Customer Sentiment",
        "Complaint Analysis",
        "AI Recommendations",
        "Product Analysis",
        "Drone Health Prediction"
    ]
)


# -----------------------------------
# DASHBOARD OVERVIEW
# -----------------------------------

if page == "Dashboard Overview":

    st.title("🚁 DJI Drone Analytics Dashboard")

    st.caption(
        "Customer Feedback, Product Performance and "
        "Complaint Intelligence"
    )

    st.divider()

    # Calculate review statistics

    total_reviews = int(
        sentiment["review_count"].sum()
    )

    positive_reviews = int(
        sentiment.loc[
            sentiment["sentiment"] == "Positive",
            "review_count"
        ].sum()
    )

    negative_count = int(
        sentiment.loc[
            sentiment["sentiment"] == "Negative",
            "review_count"
        ].sum()
    )

    average_rating = (
        sentiment["average_rating"] *
        sentiment["review_count"]
    ).sum() / total_reviews if total_reviews > 0 else 0

    # Dashboard metrics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Reviews",
        total_reviews
    )

    col2.metric(
        "Positive Reviews",
        positive_reviews
    )

    col3.metric(
        "Negative Reviews",
        negative_count
    )

    col4.metric(
        "Weighted Average Rating",
        f"{average_rating:.2f}/5"
    )

    st.divider()

    # Sentiment distribution

    st.subheader("Customer Sentiment Distribution")

    sentiment_chart = sentiment.set_index(
        "sentiment"
    )["review_count"]

    st.bar_chart(sentiment_chart)

    # Complaint categories

    st.subheader("Complaint Categories")

    complaint_counts = (
        complaints["complaint_category"]
        .value_counts()
    )

    st.bar_chart(complaint_counts)

    st.info(
        "Dashboard insights are based on the available "
        "Amazon DJI customer review dataset."
    )


# -----------------------------------
# CUSTOMER SENTIMENT
# -----------------------------------

elif page == "Customer Sentiment":

    st.title("Customer Sentiment Analysis")

    st.dataframe(
        sentiment,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Sentiment Percentage")

    st.bar_chart(
        sentiment.set_index(
            "sentiment"
        )["percentage"]
    )


# -----------------------------------
# COMPLAINT ANALYSIS
# -----------------------------------

elif page == "Complaint Analysis":

    st.title("Customer Complaint Analysis")

    st.dataframe(
        complaints,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Complaint Category Distribution")

    st.bar_chart(
        complaints.set_index(
            "complaint_category"
        )
    )


# -----------------------------------
# AI RECOMMENDATIONS
# -----------------------------------

elif page == "AI Recommendations":

    st.title(
        "AI-Generated Improvement Recommendations"
    )

    st.dataframe(
        recommendations,
        use_container_width=True,
        hide_index=True
    )


# -----------------------------------
# PRODUCT ANALYSIS
# -----------------------------------

elif page == "Product Analysis":

    st.title("DJI Product Review Performance")

    st.dataframe(
        products,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Product Average Ratings")

    st.bar_chart(
        products.set_index(
            "product_title"
        )["average_rating"]
    )


# -----------------------------------
# DRONE HEALTH PREDICTION
# -----------------------------------

elif page == "Drone Health Prediction":

    st.title("🚁 Drone Health Prediction")

    st.write(
        "Enter a drone problem description to identify "
        "possible problems and estimate severity."
    )

    st.divider()

    description = st.text_area(
        "Enter Drone Condition or Problem Description",

        placeholder=(
            "Example: The drone camera is not working "
            "and GPS signal keeps disconnecting."
        ),

        height=150
    )

    if st.button(
        "Analyse Drone Condition",
        type="primary"
    ):

        if not description.strip():

            st.warning(
                "Please enter a drone description."
            )

        else:

            try:

                # Binary classification

                binary_prediction = binary_model.predict(
                    [description]
                )[0]

                # Severity classification

                severity_prediction = severity_model.predict(
                    [description]
                )[0]

                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Problem Identification",
                    str(binary_prediction)
                )

                col2.metric(
                    "Estimated Severity",
                    str(severity_prediction)
                )

                # Prediction interpretation

                if (
                    str(binary_prediction).strip().lower()
                    == "problem"
                ):

                    st.warning(
                        "A possible drone problem was identified. "
                        "Further technical inspection is recommended."
                    )

                else:

                    st.success(
                        "The description was classified as Normal."
                    )

                st.caption(
                    "Predictions are estimates generated by trained "
                    "machine-learning models, not confirmed diagnoses."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "DJI Drone Analytics Software | Unit 24 "
    "Advanced Programming for Data Analysis"
)
