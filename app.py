import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import category_encoders as ce

# ──────────────────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Used Car Price Appraiser | ML Portfolio",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ──────────────────────────────────────────────────────────────
# Custom CSS — Premium Dark Theme with Glassmorphism
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global ── */
    *, html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0E1117 0%, #151922 50%, #1A1D26 100%);
    }

    /* ── Hide Streamlit defaults ── */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
    }

    /* ── Hero Section ── */
    .hero-container {
        text-align: center;
        padding: 0.5rem 1rem 1.5rem;
        position: relative;
    }
    .hero-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(78,205,196,0.15));
        border: 1px solid rgba(108,99,255,0.3);
        color: #6C63FF;
        padding: 0.4rem 1.2rem;
        border-radius: 50px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FFFFFF 0%, #A8B2D1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1.15rem;
        color: #8892B0;
        margin-top: 0.8rem;
        font-weight: 400;
        max-width: 600px;
        margin-left: auto;
        margin-right: auto;
        line-height: 1.6;
        text-align: center;
    }
    .hero-divider {
        width: 80px;
        height: 4px;
        background: linear-gradient(90deg, #6C63FF, #4ECDC4);
        margin: 2rem auto 0;
        border-radius: 2px;
    }

    /* ── Glass Cards ── */
    .glass-card {
        background: rgba(26,29,38,0.6);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(108,99,255,0.15);
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .glass-card:hover {
        border-color: rgba(108,99,255,0.35);
        box-shadow: 0 8px 32px rgba(108,99,255,0.1);
        transform: translateY(-2px);
    }

    /* ── Section Titles ── */
    .section-label {
        display: inline-block;
        color: #6C63FF;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    .section-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #E6F1FF;
        margin: 0 0 0.5rem;
    }
    .section-desc {
        color: #8892B0;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    /* ── Prediction Result ── */
    .prediction-result {
        background: linear-gradient(135deg, rgba(78,205,196,0.08), rgba(108,99,255,0.08));
        border: 1px solid rgba(78,205,196,0.25);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        animation: fadeInUp 0.6s ease-out;
    }
    .prediction-label {
        font-size: 0.85rem;
        color: #8892B0;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .prediction-price {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4ECDC4, #6C63FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
    }
    .prediction-note {
        color: #5A6478;
        font-size: 0.8rem;
        margin-top: 0.8rem;
        font-style: italic;
    }

    .error-result {
        background: rgba(255,107,107,0.08);
        border: 1px solid rgba(255,107,107,0.25);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        color: #FF6B6B;
    }

    /* ── Metric Cards ── */
    .metric-card {
        background: rgba(26,29,38,0.6);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(108,99,255,0.12);
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        border-color: rgba(108,99,255,0.3);
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(108,99,255,0.08);
    }
    .metric-icon {
        font-size: 1.8rem;
        margin-bottom: 0.5rem;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #E6F1FF;
        margin: 0.3rem 0;
    }
    .metric-name {
        font-size: 0.8rem;
        color: #8892B0;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }
    .metric-desc {
        font-size: 0.78rem;
        color: #5A6478;
        margin-top: 0.4rem;
        line-height: 1.4;
    }

    /* ── Tech Stack Cards ── */
    .tech-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 1rem;
        margin-top: 1rem;
    }
    .tech-card {
        background: rgba(26,29,38,0.5);
        border: 1px solid rgba(108,99,255,0.1);
        border-radius: 12px;
        padding: 1.2rem 1rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    .tech-card:hover {
        border-color: rgba(108,99,255,0.3);
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(108,99,255,0.06);
    }
    .tech-icon {
        font-size: 2rem;
        margin-bottom: 0.4rem;
    }
    .tech-name {
        color: #E6F1FF;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .tech-role {
        color: #5A6478;
        font-size: 0.75rem;
        margin-top: 0.2rem;
    }

    /* ── Pipeline Steps ── */
    .pipeline-step {
        display: flex;
        align-items: flex-start;
        gap: 1rem;
        padding: 1rem 0;
        border-bottom: 1px solid rgba(108,99,255,0.06);
    }
    .pipeline-step:last-child {
        border-bottom: none;
    }
    .step-number {
        background: linear-gradient(135deg, #6C63FF, #4ECDC4);
        color: white;
        width: 32px;
        height: 32px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.85rem;
        flex-shrink: 0;
    }
    .step-content h4 {
        color: #E6F1FF;
        margin: 0 0 0.3rem;
        font-size: 0.95rem;
    }
    .step-content p {
        color: #8892B0;
        margin: 0;
        font-size: 0.85rem;
        line-height: 1.5;
    }

    /* ── Button Override ── */
    .stButton > button {
        background: linear-gradient(135deg, #6C63FF 0%, #5A52E0 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2.5rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        letter-spacing: 0.5px !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
        box-shadow: 0 4px 15px rgba(108,99,255,0.25) !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #5A52E0 0%, #4840C7 100%) !important;
        box-shadow: 0 6px 25px rgba(108,99,255,0.4) !important;
        transform: translateY(-1px) !important;
    }
    .stButton > button:active {
        transform: translateY(0) !important;
    }

    /* ── Select box & Input styling ── */
    .stSelectbox > div > div,
    .stNumberInput > div > div > input,
    .stSlider > div {
        border-radius: 10px !important;
    }

    /* ── Animations ── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        padding: 2rem 0;
        color: #5A6478;
        font-size: 0.8rem;
        border-top: 1px solid rgba(108,99,255,0.08);
        margin-top: 3rem;
    }
    .footer a {
        color: #6C63FF;
        text-decoration: none;
    }

    /* ── Divider ── */
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(108,99,255,0.2), transparent);
        margin: 2.5rem 0;
    }

    /* ── Tabs styling ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 20px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Load Model & Data (cached)
# ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    """Load pre-exported model files if they exist."""
    base = os.path.dirname(os.path.abspath(__file__))
    model = joblib.load(os.path.join(base, "model.joblib"))
    encoder = joblib.load(os.path.join(base, "encoder.joblib"))
    car_data = joblib.load(os.path.join(base, "car_data.joblib"))
    return model, encoder, car_data


@st.cache_resource
def train_from_csv():
    """
    Train the model directly from used_cars.csv — replicates the
    exact pipeline from the Colab notebook so deployment works
    without needing pre-exported .joblib files.
    """
    base = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base, "used_cars.csv")
    df = pd.read_csv(csv_path)

    # ── Data Cleaning (matches notebook Cell 5) ──
    df['price'] = (
        df['price'].astype(str)
        .str.replace('$', '', regex=False)
        .str.replace(',', '', regex=False)
        .astype(float)
    )
    df['milage'] = (
        df['milage'].astype(str)
        .str.replace(' mi.', '', regex=False)
        .str.replace(',', '', regex=False)
        .astype(float)
    )

    # Feature engineering
    current_year = 2024
    df['vehicle_age'] = current_year - df['model_year']
    df.drop('model_year', axis=1, inplace=True)

    # Binary encoding
    df['clean_title'] = df['clean_title'].apply(lambda x: 1 if x == 'Yes' else 0)
    df['accident'] = df['accident'].apply(lambda x: 0 if str(x) == 'None reported' else 1)
    df.fillna('Unknown', inplace=True)

    # ── Outlier Removal (IQR on price — matches notebook Cell 7) ──
    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = max(500, Q1 - 1.5 * IQR)
    upper_bound = Q3 + 1.5 * IQR
    df_filtered = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)].copy()

    # ── Train-Test Split (matches notebook Cell 9) ──
    X = df_filtered.drop('price', axis=1)
    y = df_filtered['price']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── Target Encoding (matches notebook Cell 11) ──
    cat_features = X.select_dtypes(include=['object']).columns.tolist()
    encoder = ce.TargetEncoder(cols=cat_features, smoothing=10)
    X_train_encoded = encoder.fit_transform(X_train, y_train)
    X_test_encoded = encoder.transform(X_test)

    # ── Model Training (matches notebook Cell 13) ──
    model = LinearRegression()
    model.fit(X_train_encoded, y_train)

    # ── Dropdown data ──
    car_data = {
        'brands': sorted(df_filtered['brand'].unique().tolist()),
        'models': sorted(df_filtered['model'].unique().tolist()),
        'fuel_types': sorted(df_filtered['fuel_type'].unique().tolist()),
        'engines': sorted(df_filtered['engine'].unique().tolist()),
        'transmissions': sorted(df_filtered['transmission'].unique().tolist()),
        'ext_colors': sorted(df_filtered['ext_col'].unique().tolist()),
        'int_colors': sorted(df_filtered['int_col'].unique().tolist()),
    }

    return model, encoder, car_data


# ── Load: prefer .joblib files, fall back to training from CSV ──
base_dir = os.path.dirname(os.path.abspath(__file__))
joblib_files_exist = all(
    os.path.exists(os.path.join(base_dir, f))
    for f in ["model.joblib", "encoder.joblib", "car_data.joblib"]
)
csv_exists = os.path.exists(os.path.join(base_dir, "used_cars.csv"))

if joblib_files_exist:
    model, encoder, car_data = load_artifacts()
elif csv_exists:
    model, encoder, car_data = train_from_csv()
else:
    model, encoder, car_data = None, None, None

model_ready = model is not None


# ──────────────────────────────────────────────────────────────
# Hero Header
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-container">
    <div class="hero-badge">🤖 Machine Learning Project</div>
    <h1 class="hero-title">Used Car Price Appraiser</h1>
    <p class="hero-subtitle">
        An intelligent price prediction tool powered by Linear Regression
        and Target Encoding — trained on thousands of real-world used car listings.
    </p>
    <div class="hero-divider"></div>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Price Predictor Section
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 0.5rem;">
    <span class="section-label">✦ Predict</span>
    <h2 class="section-title">Get Your Estimate</h2>
    <p class="section-desc">Enter the vehicle specifications below to receive an AI-generated price estimate.</p>
</div>
""", unsafe_allow_html=True)

if not model_ready:
    st.error(
        "⚠️ **Could not load model.** Please ensure either the `.joblib` model files "
        "or `used_cars.csv` are present in the project directory."
    )
    # Use demo data for UI preview only
    dropdown_brands = ["Toyota", "Honda", "Ford", "BMW", "Mercedes-Benz"]
    dropdown_models = ["Camry LE", "Civic LX", "F-150 XLT", "328 i", "C-Class C 300"]
    dropdown_fuel = ["Gasoline", "Diesel", "Hybrid", "E85 Flex Fuel"]
    dropdown_engines = ["2.5L 4-Cylinder", "3.5L V6", "2.0L Turbo"]
    dropdown_trans = ["Automatic", "6-Speed A/T", "CVT"]
    dropdown_ext = ["Black", "White", "Silver", "Blue", "Red"]
    dropdown_int = ["Black", "Gray", "Beige", "Brown"]
else:
    dropdown_brands = car_data["brands"]
    dropdown_models = car_data["models"]
    dropdown_fuel = car_data["fuel_types"]
    dropdown_engines = car_data["engines"]
    dropdown_trans = car_data["transmissions"]
    dropdown_ext = car_data["ext_colors"]
    dropdown_int = car_data["int_colors"]


# ── Input Form ──
with st.container():
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("##### 🏷️ Vehicle Details")
        brand = st.selectbox("Brand", options=dropdown_brands, index=0, key="brand")
        car_model = st.selectbox("Model", options=dropdown_models, index=0, key="model")
        model_year = st.slider("Model Year", min_value=1990, max_value=2024, value=2020, key="year")
        mileage = st.number_input("Mileage (miles)", min_value=0, max_value=500000, value=45000, step=1000, key="mileage")
        fuel_type = st.selectbox("Fuel Type", options=dropdown_fuel, index=0, key="fuel")
        engine = st.selectbox("Engine", options=dropdown_engines, index=0, key="engine")

    with col2:
        st.markdown("##### 🎨 Appearance & History")
        transmission = st.selectbox("Transmission", options=dropdown_trans, index=0, key="trans")
        ext_color = st.selectbox("Exterior Color", options=dropdown_ext, index=0, key="ext_col")
        int_color = st.selectbox("Interior Color", options=dropdown_int, index=0, key="int_col")
        accident = st.selectbox("Accident History", options=["None reported", "At least 1 accident or damage reported"], index=0, key="accident")
        clean_title = st.selectbox("Clean Title", options=["Yes", "No"], index=0, key="title")

    st.markdown("")  # spacer

    # ── Predict Button ──
    predict_clicked = st.button("🔍  Predict Price", use_container_width=True, key="predict_btn")

    if predict_clicked:
        if not model_ready:
            st.markdown("""
            <div class="error-result">
                <p>⚠️ Cannot predict — model is not loaded. See instructions above.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Build input DataFrame matching the training schema
            user_data = pd.DataFrame({
                "brand": [brand],
                "model": [car_model],
                "milage": [mileage],
                "fuel_type": [fuel_type],
                "engine": [engine],
                "transmission": [transmission],
                "ext_col": [ext_color],
                "int_col": [int_color],
                "accident": [0 if accident == "None reported" else 1],
                "clean_title": [1 if clean_title == "Yes" else 0],
                "vehicle_age": [2024 - model_year],
            })

            try:
                # Encode & predict
                user_data_encoded = encoder.transform(user_data)
                predicted_price = model.predict(user_data_encoded)[0]

                if predicted_price < 0:
                    st.markdown("""
                    <div class="error-result">
                        <p>The model is predicting a negative value for this combination.
                        Try adjusting the specifications — some rare combinations may produce unreliable estimates.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="prediction-result">
                        <p class="prediction-label">Estimated Market Value</p>
                        <p class="prediction-price">${predicted_price:,.2f}</p>
                        <p class="prediction-note">
                            Based on Linear Regression analysis of similar vehicles in the dataset.
                            Actual prices may vary based on condition, location, and market demand.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

            except Exception as e:
                st.markdown(f"""
                <div class="error-result">
                    <p>⚠️ Prediction error: {str(e)}</p>
                </div>
                """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Divider
# ──────────────────────────────────────────────────────────────
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Model Performance Metrics
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 1.5rem;">
    <span class="section-label">✦ Performance</span>
    <h2 class="section-title">Model Evaluation</h2>
    <p class="section-desc">
        How well the model performs on unseen test data (20% holdout split).
    </p>
</div>
""", unsafe_allow_html=True)

m1, m2, m3 = st.columns(3, gap="medium")

with m1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-icon">🎯</div>
        <div class="metric-name">Mean Absolute Error</div>
        <div class="metric-value">$8,880.58</div>
        <div class="metric-desc">On average, predictions are within ~$8.9K of the actual price</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-icon">📏</div>
        <div class="metric-name">Root Mean Squared Error</div>
        <div class="metric-value">$12,467.86</div>
        <div class="metric-desc">Penalizes larger errors more heavily than MAE</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-icon">📊</div>
        <div class="metric-name">R-Squared (R²)</div>
        <div class="metric-value">0.6454</div>
        <div class="metric-desc">The model explains ~64.5% of the variance in car prices</div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Divider
# ──────────────────────────────────────────────────────────────
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# About the Project
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 1.5rem;">
    <span class="section-label">✦ About</span>
    <h2 class="section-title">Project Overview</h2>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="glass-card">
    <p class="section-desc" style="margin-bottom: 1rem;">
        This project tackles the challenge of predicting used car prices using machine learning.
        With a dataset of <strong style="color:#E6F1FF;">4,000+ real-world listings</strong>,
        I built a Linear Regression model that learns the relationship between a vehicle's
        specifications and its market price.
    </p>
    <p class="section-desc">
        The key innovation is the use of <strong style="color:#6C63FF;">Target Encoding</strong>
        to handle high-cardinality categorical features (like brand, model, and engine type).
        Traditional One-Hot Encoding would create thousands of sparse columns — Target Encoding
        replaces each category with the mean target value, producing a single dense column
        per feature while preserving predictive information.
    </p>
</div>
""", unsafe_allow_html=True)

# ── ML Pipeline Steps ──
st.markdown("""
<div class="glass-card">
    <h3 style="color:#E6F1FF; font-size:1.1rem; margin-bottom:1rem;">🔬 ML Pipeline</h3>
    <div class="pipeline-step">
        <div class="step-number">1</div>
        <div class="step-content">
            <h4>Data Cleaning</h4>
            <p>Parsed price & mileage strings, engineered <code>vehicle_age</code>, and binary-encoded accident/title fields.</p>
        </div>
    </div>
    <div class="pipeline-step">
        <div class="step-number">2</div>
        <div class="step-content">
            <h4>Outlier Removal</h4>
            <p>Applied IQR-based filtering on the target variable to remove extreme price outliers.</p>
        </div>
    </div>
    <div class="pipeline-step">
        <div class="step-number">3</div>
        <div class="step-content">
            <h4>Train-Test Split</h4>
            <p>80/20 split performed <em>before</em> encoding to prevent data leakage.</p>
        </div>
    </div>
    <div class="pipeline-step">
        <div class="step-number">4</div>
        <div class="step-content">
            <h4>Target Encoding</h4>
            <p>Categorical features encoded using mean target value with smoothing factor of 10.</p>
        </div>
    </div>
    <div class="pipeline-step">
        <div class="step-number">5</div>
        <div class="step-content">
            <h4>Model Training</h4>
            <p>Scikit-Learn's LinearRegression fitted on the encoded training set.</p>
        </div>
    </div>
    <div class="pipeline-step">
        <div class="step-number">6</div>
        <div class="step-content">
            <h4>Evaluation</h4>
            <p>Model evaluated on the holdout test set using MAE, RMSE, and R² metrics.</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Divider
# ──────────────────────────────────────────────────────────────
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Tech Stack
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 1rem;">
    <span class="section-label">✦ Tech Stack</span>
    <h2 class="section-title">Built With</h2>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="tech-grid">
    <div class="tech-card">
        <div class="tech-icon">🐍</div>
        <div class="tech-name">Python</div>
        <div class="tech-role">Core Language</div>
    </div>
    <div class="tech-card">
        <div class="tech-icon">🐼</div>
        <div class="tech-name">Pandas</div>
        <div class="tech-role">Data Wrangling</div>
    </div>
    <div class="tech-card">
        <div class="tech-icon">🔬</div>
        <div class="tech-name">Scikit-Learn</div>
        <div class="tech-role">ML Modeling</div>
    </div>
    <div class="tech-card">
        <div class="tech-icon">🏷️</div>
        <div class="tech-name">Category Encoders</div>
        <div class="tech-role">Target Encoding</div>
    </div>
    <div class="tech-card">
        <div class="tech-icon">📊</div>
        <div class="tech-name">NumPy</div>
        <div class="tech-role">Computation</div>
    </div>
    <div class="tech-card">
        <div class="tech-icon">🚀</div>
        <div class="tech-name">Streamlit</div>
        <div class="tech-role">Web Application</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <p>Built with ❤️ using Streamlit &nbsp;•&nbsp; Machine Learning Portfolio Project</p>
    <p style="margin-top: 0.3rem;">
        <a href="https://github.com" target="_blank">GitHub</a>
        &nbsp;•&nbsp;
        <a href="https://linkedin.com" target="_blank">LinkedIn</a>
    </p>
</div>
""", unsafe_allow_html=True)
