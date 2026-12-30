
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime

# ==========================================================
# 1. APPLICATION CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="DJI | Drone Intelligence",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "dji_analysis"
MODEL_DIR = BASE_DIR / "results"

# ==========================================================
# 2. PROFESSIONAL UI DESIGN
# ==========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F4F7FB;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #101D32;
}

[data-testid="stSidebar"] * {
    color: #E7EDF7 !important;
}

[data-testid="stSidebar"] hr {
    border-color: #30415B;
}

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #15263F;
    margin-bottom: 2px;
}

.subtitle {
    color: #718096;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    color: #192B45;
    font-size: 20px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 12px;
}

.metric-card {
    background: #FFFFFF;
    padding: 21px;
    border-radius: 13px;
    border: 1px solid #E5EAF1;
    box-shadow: 0 3px 12px rgba(20, 40, 70, 0.04);
    min-height: 112px;
}

.metric-label {
    font-size: 12px;
    font-weight: 600;
    color: #718096;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: #172B4D;
    margin-top: 9px;
}

.metric-note {
    color: #8492A6;
    font-size: 11px;
    margin-top: 5px;
}

.panel {
    background: white;
    padding: 20px;
    border: 1px solid #E5EAF1;
    border-radius: 13px;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E5EAF1;
    padding: 16px;
    border-radius: 12px;
}

.stButton > button {
    background: #1769AA;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button:hover {
    background: #10548D;
    color: white;
}

.stDownloadButton > button {
    border-radius: 8px;
    font-weight: 600;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E5EAF1;
    border-radius: 10px;
}

.footer {
    color: #8995A6;
    font-size: 11px;
    text-align: center;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. HELPER FUNCTIONS
# ==========================================================

def metric_card(label, value, note=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def section_title(title, description=None):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )

    if description:
        st.caption(description)


def show_dataframe(data, height=350):
    if data is not None and not data.empty:
        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True,
            height=height
        )
    else:
        st.info("No records are available.")


def download_csv(data, filename, label="Download CSV"):
    if data is not None and not data.empty:
        st.download_button(
            label=label,
            data=data.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv"
        )


def safe_percentage(value, total):
    return (value / total * 100) if total > 0 else 0


# ==========================================================
# 4. LOAD DATASETS
# ==========================================================

@st.cache_data
def load_data():

    files = {
        "sentiment": "dji_sentiment_summary.csv",
        "complaints": "dji_complaint_analysis.csv",
        "recommendations": "dji_improvement_recommendations.csv",
        "products": "dji_product_review_summary.csv",
        "negative_reviews": "dji_negative_reviews.csv"
    }

    datasets = {}

    for key, filename in files.items():

        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing dataset: {path}"
            )

        datasets[key] = pd.read_csv(path)

    trends_path = DATA_DIR / "monthly_review_trends.csv"

    if trends_path.exists():
        datasets["trends"] = pd.read_csv(trends_path)
    else:
        datasets["trends"] = pd.DataFrame()

    return datasets


# ==========================================================
# 5. LOAD MACHINE LEARNING MODELS
# ==========================================================

@st.cache_resource
def load_models():

    binary_path = MODEL_DIR / "binary_model.pkl"
    severity_path = MODEL_DIR / "severity_svm_model.pkl"

    if not binary_path.exists():
        raise FileNotFoundError(binary_path)

    if not severity_path.exists():
        raise FileNotFoundError(severity_path)

    binary_model = joblib.load(binary_path)
    severity_model = joblib.load(severity_path)

    return binary_model, severity_model


# ==========================================================
# 6. RESOURCE VALIDATION
# ==========================================================

try:

    datasets = load_data()

    sentiment = datasets["sentiment"]
    complaints = datasets["complaints"]
    recommendations = datasets["recommendations"]
    products = datasets["products"]
    negative_reviews = datasets["negative_reviews"]
    trends = datasets["trends"]

    binary_model, severity_model = load_models()

except Exception as error:

    st.error("Unable to initialize the DJI Analytics application.")

    st.exception(error)

    st.stop()


required_columns = {
    "sentiment": ["sentiment", "review_count", "average_rating"],
    "complaints": ["complaint_category"],
    "recommendations": ["priority"],
    "products": ["product_title", "average_rating"],
}

validation_errors = []

for name, columns in required_columns.items():

    dataset = datasets[name]

    missing = [
        column for column in columns
        if column not in dataset.columns
    ]

    if missing:
        validation_errors.append(
            f"{name}: missing columns {missing}"
        )

if validation_errors:

    st.error("Dataset structure validation failed.")

    for error in validation_errors:
        st.write(f"• {error}")

    st.stop()


# ==========================================================
# 7. GLOBAL CALCULATIONS
# ==========================================================

sentiment["review_count"] = pd.to_numeric(
    sentiment["review_count"], errors="coerce"
).fillna(0)

sentiment["average_rating"] = pd.to_numeric(
    sentiment["average_rating"], errors="coerce"
)

total_reviews = int(sentiment["review_count"].sum())

positive_reviews = int(
    sentiment.loc[
        sentiment["sentiment"].str.lower() == "positive",
        "review_count"
    ].sum()
)

negative_reviews_count = int(
    sentiment.loc[
        sentiment["sentiment"].str.lower() == "negative",
        "review_count"
    ].sum()
)

neutral_reviews = int(
    sentiment.loc[
        sentiment["sentiment"].str.lower() == "neutral",
        "review_count"
    ].sum()
)

weighted_rating = (
    (
        sentiment["average_rating"].fillna(0)
        * sentiment["review_count"]
    ).sum() / total_reviews
    if total_reviews > 0 else 0
)

positive_percentage = safe_percentage(
    positive_reviews, total_reviews
)

negative_percentage = safe_percentage(
    negative_reviews_count, total_reviews
)


# ==========================================================
# 8. SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.markdown(
    """
    <div style="padding: 12px 0 20px 0;">
        <div style="font-size:30px;font-weight:800;">
            🚁 NEWBORN AI
        </div>
        <div style="font-size:11px;color:#9AADC5;">
            DRONE INTELLIGENCE PLATFORM
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN NAVIGATION",
    [
        "Dashboard Overview",
        "Customer Sentiment",
        "Complaint Analysis",
        "AI Recommendations",
        "Product Analysis",
        "Drone Health Prediction",
        "Customer Review Trends"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### SYSTEM INFORMATION")

st.sidebar.caption("Platform: DJI Drone Analytics")
st.sidebar.caption("Analytics Engine: Python & Pandas")
st.sidebar.caption("ML Engine: Scikit-learn")
st.sidebar.caption("Interface: Streamlit")

st.sidebar.divider()

st.sidebar.caption(
    f"Last application session: {datetime.now().strftime('%d %b %Y')}"
)


# ==========================================================
# 9. DASHBOARD OVERVIEW
# ==========================================================

if page == "Dashboard Overview":

    st.markdown(
        '<div class="main-title">DJI Drone Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Executive overview | Customer intelligence | Product performance'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Reviews",
            f"{total_reviews:,}",
            "Available customer feedback"
        )

    with col2:
        metric_card(
            "Positive Reviews",
            f"{positive_reviews:,}",
            f"{positive_percentage:.1f}% of total reviews"
        )

    with col3:
        metric_card(
            "Negative Reviews",
            f"{negative_reviews_count:,}",
            f"{negative_percentage:.1f}% of total reviews"
        )

    with col4:
        metric_card(
            "Average Rating",
            f"{weighted_rating:.2f}/5",
            "Weighted customer rating"
        )

    st.divider()

    # CHARTS

    left, right = st.columns(2)

    with left:

        section_title(
            "Customer Sentiment Distribution",
            "Distribution of customer opinions."
        )

        st.bar_chart(
            sentiment.set_index("sentiment")["review_count"],
            color="#2878B5"
        )

    with right:

        section_title(
            "Complaint Category Distribution",
            "Most frequently reported complaint categories."
        )

        complaint_counts = complaints[
            "complaint_category"
        ].value_counts()

        st.bar_chart(
            complaint_counts,
            color="#D97757"
        )

    st.divider()

    section_title("Executive Insights")

    insight1, insight2 = st.columns(2)

    with insight1:

        st.markdown('<div class="panel">', unsafe_allow_html=True)

        st.markdown("**Customer Satisfaction**")

        st.write(
            f"Positive feedback represents "
            f"{positive_percentage:.1f}% of recorded reviews."
        )

        st.write(
            f"The weighted average customer rating is "
            f"{weighted_rating:.2f} out of 5."
        )

        st.markdown('</div>', unsafe_allow_html=True)

    with insight2:

        st.markdown('<div class="panel">', unsafe_allow_html=True)

        st.markdown("**Customer Experience Risks**")

        st.write(
            f"{negative_reviews_count:,} negative reviews "
            "have been recorded."
        )

        st.write(
            "Complaint categories can help identify areas "
            "requiring further investigation."
        )

        st.markdown('</div>', unsafe_allow_html=True)

    st.info(
        "All dashboard indicators are calculated from the available "
        "DJI customer review datasets. Review volume does not represent "
        "actual product sales."
    )


# ==========================================================
# 10. CUSTOMER SENTIMENT
# ==========================================================

elif page == "Customer Sentiment":

    st.markdown(
        '<div class="main-title">Customer Sentiment Intelligence</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Analyse customer opinions and identify negative feedback."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        metric_card(
            "Total Reviews",
            f"{total_reviews:,}"
        )

    with col2:
        metric_card(
            "Positive Sentiment",
            f"{positive_percentage:.1f}%"
        )

    st.divider()

    section_title("Sentiment Summary")

    st.bar_chart(
        sentiment.set_index("sentiment")["percentage"],
        color="#2878B5"
    )

    section_title("Sentiment Records")

    show_dataframe(sentiment)

    download_csv(
        sentiment,
        "dji_sentiment_summary.csv"
    )

    st.divider()

    section_title(
        "Negative Customer Reviews",
        "Review records requiring further attention."
    )

    show_dataframe(negative_reviews, height=450)

    download_csv(
        negative_reviews,
        "dji_negative_reviews.csv"
    )


# ==========================================================
# 11. COMPLAINT ANALYSIS
# ==========================================================

elif page == "Complaint Analysis":

    st.markdown(
        '<div class="main-title">Complaint Intelligence</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Identify recurring customer complaints and product issues."
    )

    st.divider()

    complaint_counts = complaints[
        "complaint_category"
    ].value_counts()

    col1, col2 = st.columns(2)

    with col1:

        metric_card(
            "Complaint Categories",
            f"{complaint_counts.shape[0]}"
        )

    with col2:

        metric_card(
            "Complaint Records",
            f"{len(complaints):,}"
        )

    st.divider()

    section_title("Complaint Category Distribution")

    st.bar_chart(
        complaint_counts,
        color="#D97757"
    )

    section_title("Complaint Analysis Records")

    show_dataframe(complaints, height=450)

    download_csv(
        complaints,
        "dji_complaint_analysis.csv"
    )


# ==========================================================
# 12. AI RECOMMENDATIONS
# ==========================================================

elif page == "AI Recommendations":

    st.markdown(
        '<div class="main-title">AI Improvement Recommendations</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Review analytical recommendations and improvement priorities."
    )

    st.divider()

    priority_counts = recommendations[
        "priority"
    ].fillna("Unspecified").astype(str).value_counts()

    col1, col2 = st.columns(2)

    with col1:

        metric_card(
            "Total Recommendations",
            f"{len(recommendations):,}"
        )

    with col2:

        metric_card(
            "Priority Levels",
            f"{priority_counts.shape[0]}"
        )

    st.divider()

    section_title("Recommendation Priority Distribution")

    st.bar_chart(
        priority_counts,
        color="#2878B5"
    )

    section_title("Improvement Recommendation Records")

    show_dataframe(recommendations, height=450)

    download_csv(
        recommendations,
        "dji_improvement_recommendations.csv"
    )


# ==========================================================
# 13. PRODUCT ANALYSIS
# ==========================================================

elif page == "Product Analysis":

    st.markdown(
        '<div class="main-title">DJI Product Performance</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Compare customer ratings and review performance across products."
    )

    st.divider()

    product_data = products.copy()

    product_data["average_rating"] = pd.to_numeric(
        product_data["average_rating"],
        errors="coerce"
    )

    valid_products = product_data.dropna(
        subset=["average_rating"]
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        metric_card(
            "Products Analysed",
            f"{len(product_data):,}"
        )

    with col2:

        metric_card(
            "Average Product Rating",
            (
                f"{valid_products['average_rating'].mean():.2f}/5"
                if not valid_products.empty else "N/A"
            )
        )

    with col3:

        metric_card(
            "Highest Product Rating",
            (
                f"{valid_products['average_rating'].max():.2f}/5"
                if not valid_products.empty else "N/A"
            )
        )

    st.divider()

    section_title("Product Rating Comparison")

    if not valid_products.empty:

        st.bar_chart(
            valid_products.set_index("product_title")[
                "average_rating"
            ],
            color="#2878B5"
        )

    else:

        st.info("No valid product rating data available.")

    section_title("Product Review Records")

    show_dataframe(product_data, height=450)

    download_csv(
        product_data,
        "dji_product_review_summary.csv"
    )


# ==========================================================
# 14. DRONE HEALTH PREDICTION
# ==========================================================

elif page == "Drone Health Prediction":

    st.markdown(
        '<div class="main-title">AI Drone Health Prediction</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Natural Language Processing and Machine Learning Analysis"
    )

    st.info(
        "Enter a description of a drone condition. The trained models "
        "will classify the condition and estimate its severity."
    )

    st.divider()

    description = st.text_area(
        "Drone Condition Description",
        placeholder=(
            "Example: The drone camera is not working and "
            "the GPS signal keeps disconnecting."
        ),
        height=160
    )

    analyse = st.button(
        "Analyse Drone Condition",
        type="primary",
        use_container_width=True
    )

    if analyse:

        if not description.strip():

            st.warning(
                "Please enter a drone condition description."
            )

        else:

            with st.spinner(
                "AI models are analysing the drone condition..."
            ):

                try:

                    binary_prediction = binary_model.predict(
                        [description]
                    )[0]

                    severity_prediction = severity_model.predict(
                        [description]
                    )[0]

                    st.divider()

                    section_title("Prediction Results")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.markdown("**Problem Identification**")

                        st.metric(
                            "Classification",
                            str(binary_prediction)
                        )

                    with col2:

                        st.markdown("**Estimated Severity**")

                        st.metric(
                            "Severity Level",
                            str(severity_prediction)
                        )

                    prediction_text = str(
                        binary_prediction
                    ).strip().lower()

                    if prediction_text == "problem":

                        st.warning(
                            "A possible drone problem was identified. "
                            "Further technical inspection is recommended."
                        )

                    elif prediction_text == "normal":

                        st.success(
                            "The model classified this condition as Normal."
                        )

                    else:

                        st.info(
                            "The model returned a classification. "
                            "Please interpret it according to the "
                            "labels used during model training."
                        )

                    # Optional confidence score

                    if hasattr(binary_model, "predict_proba"):

                        probabilities = binary_model.predict_proba(
                            [description]
                        )[0]

                        confidence = float(
                            max(probabilities) * 100
                        )

                        st.metric(
                            "Model Classification Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.caption(
                            "This is the model's predicted class probability, "
                            "not a guarantee of real-world accuracy."
                        )

                    st.divider()

                    st.markdown("**Technical Interpretation**")

                    st.write(
                        "The binary classification model identifies "
                        "whether the supplied description resembles a "
                        "normal condition or a possible problem."
                    )

                    st.write(
                        "The severity model estimates the severity "
                        "category based on the supplied text."
                    )

                    st.warning(
                        "Machine-learning predictions are estimates. "
                        "They do not replace professional engineering "
                        "inspection or manufacturer diagnostics."
                    )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )


# ==========================================================
# 15. CUSTOMER REVIEW TRENDS
# ==========================================================

elif page == "Customer Review Trends":

    st.markdown(
        '<div class="main-title">Customer Review Trends</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Historical customer feedback activity and monthly trends."
    )

    st.divider()

    if trends.empty:

        st.warning(
            "Monthly review trends dataset was not found."
        )

    else:

        if not {
            "review_date",
            "review_count"
        }.issubset(trends.columns):

            st.error(
                "The trends dataset must contain review_date "
                "and review_count columns."
            )

        else:

            trends = trends.copy()

            trends["review_date"] = pd.to_datetime(
                trends["review_date"],
                errors="coerce"
            )

            trends["review_count"] = pd.to_numeric(
                trends["review_count"],
                errors="coerce"
            )

            trends = trends.dropna(
                subset=["review_date", "review_count"]
            )

            if trends.empty:

                st.warning(
                    "No valid monthly trend records are available."
                )

            else:

                # Date filtering

                min_date = trends["review_date"].min().date()
                max_date = trends["review_date"].max().date()

                date_range = st.date_input(
                    "Select review period",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date
                )

                if isinstance(date_range, tuple) and len(date_range) == 2:

                    start_date, end_date = date_range

                    filtered_trends = trends[
                        trends["review_date"].dt.date.between(
                            start_date, end_date
                        )
                    ]

                else:

                    filtered_trends = trends

                if filtered_trends.empty:

                    st.warning(
                        "No records found for the selected date range."
                    )

                else:

                    total_trend_reviews = int(
                        filtered_trends["review_count"].sum()
                    )

                    peak_index = filtered_trends[
                        "review_count"
                    ].idxmax()

                    peak_month = filtered_trends.loc[
                        peak_index, "review_date"
                    ].strftime("%B %Y")

                    peak_count = int(
                        filtered_trends.loc[
                            peak_index, "review_count"
                        ]
                    )

                    average_reviews = filtered_trends[
                        "review_count"
                    ].mean()

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        metric_card(
                            "Total Reviews",
                            f"{total_trend_reviews:,}"
                        )

                    with col2:

                        metric_card(
                            "Peak Review Month",
                            peak_month
                        )

                    with col3:

                        metric_card(
                            "Peak Monthly Reviews",
                            f"{peak_count:,}",
                            f"Average: {average_reviews:.1f}"
                        )

                    st.divider()

                    section_title(
                        "Monthly Customer Review Activity"
                    )

                    monthly_chart = filtered_trends.set_index(
                        "review_date"
                    )["review_count"]

                    st.line_chart(
                        monthly_chart,
                        color="#2878B5"
                    )

                    section_title("Monthly Review Records")

                    show_dataframe(
                        filtered_trends,
                        height=400
                    )

                    download_csv(
                        filtered_trends,
                        "dji_monthly_review_trends.csv"
                    )


# ==========================================================
# 16. FOOTER
# ==========================================================

st.divider()

st.markdown("""
<div class="footer">

    <b>NEWBORN AI | DJI DRONE ANALYTICS</b><br>

    Customer Intelligence • Machine Learning • Product Analytics<br>

    Unit 24 – Advanced Programming for Data Analysis

</div>
""", unsafe_allow_html=True)
