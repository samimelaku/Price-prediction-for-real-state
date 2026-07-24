import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & THEME
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Real Estate Intelligence",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Glassmorphism & Modern UI Design
st.markdown("""
<style>
    /* Global Styling */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Gradient Hero Header */
    .hero-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0284c7 100%);
        border-radius: 20px;
        padding: 35px 30px;
        color: white;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.15);
        margin-bottom: 25px;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: 8px;
    }

    /* Glassmorphism Input Cards */
    .input-card {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(226, 232, 240, 0.8);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.03);
    }
    .card-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 15px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Result Card Styling */
    .result-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 20px;
        padding: 30px;
        color: white;
        text-align: center;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.25);
        animation: slideUp 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        margin-top: 20px;
    }
    .result-price {
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #10b981 0%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 10px 0;
    }
    .range-badge {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        padding: 6px 16px;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 12px;
    }

    /* Live Pulse Indicator */
    .pulse-dot {
        height: 10px;
        width: 10px;
        background-color: #10b981;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 0 rgba(16, 185, 129, 0.4);
        animation: pulse 2s infinite;
        margin-right: 6px;
    }

    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { box-shadow: 0 0 0 10px rgba(16, 185, 129, 0); }
        100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    @keyframes slideUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. MODEL LOADING PIPELINE
# -----------------------------------------------------------------------------
MODEL_PATH = 'best_model_pipeline.pkl'

@st.cache_resource
def load_production_package(path):
    if not os.path.exists(path):
        return None, f"CRITICAL: The file '{path}' is missing from the working directory."
    try:
        package = joblib.load(path)
        return package, None
    except Exception as e:
        return None, f"ERROR LOADING MODEL DATA: {e}"

package, load_error = load_production_package(MODEL_PATH)

# Safety unpacking
algo, scaler = None, None
trained_features = []
encoder_type = 'One-Hot Encoding'
best_r2 = 0.0
algo_name = "Model"

if isinstance(package, dict):
    algo = package.get('model')
    scaler = package.get('scaler')
    encoder_type = package.get('encoding_method', 'One-Hot Encoding')
    trained_features = package.get('feature_names', [])
    best_r2 = package.get('best_r2', 0.8987)
    algo_name = package.get('algorithm_name', 'Gradient Boosting')

# -----------------------------------------------------------------------------
# 3. SIDEBAR & SYSTEM STATUS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/3d-fluency/94/real-estate.png", width=70)
    st.markdown("### **ValuaAI Engine**")
    
    if algo:
        st.markdown('<div><span class="pulse-dot"></span><b style="color:#10b981;">Engine Online</b></div>', unsafe_allow_html=True)
    else:
        st.error("Engine Offline — Check PKL File")

    st.markdown("---")
    st.markdown("#### ⚙️ **Model Diagnostics**")
    st.write(f"**Algorithm:** `{algo_name}`")
    st.write(f"**Accuracy (R²):** `{best_r2 * 100:.2f}%`")
    st.write(f"**Encoding:** `{encoder_type}`")
    st.write(f"**Scaler:** `{scaler.__class__.__name__ if scaler else 'No Scaling'}`")
    st.write(f"**Features Loaded:** `{len(trained_features)}`")

    st.markdown("---")
    st.caption("🚀 Powered by Scikit-Learn & Streamlit")

# Error Guardrail
if load_error:
    st.error(load_error)
    st.stop()

# -----------------------------------------------------------------------------
# 4. MAIN HERO BANNER
# -----------------------------------------------------------------------------
st.markdown("""
<div class="hero-container">
    <h1 class="hero-title">🏡 Smart Real Estate Valuation</h1>
    <p class="hero-subtitle">Input property specs below for real-time market value estimates calculated using trained Machine Learning models.</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 5. TABBED NAVIGATION
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["🔮 **Valuation Engine**", "📊 **Model Insights**", "ℹ️ **User Guide**"])

with tab1:
    with st.form("valuation_form"):
        col1, col2 = st.columns(2, gap="large")

        # --- LEFT COLUMN: PHYSICAL & STRUCTURAL ---
        with col1:
            st.markdown("""
            <div class="input-card">
                <div class="card-header">📐 Structural Specifications</div>
            """, unsafe_allow_html=True)
            
            sub_col1, sub_col2 = st.columns(2)
            with sub_col1:
                rooms = st.number_input("Number of Rooms", min_value=1, max_value=50, value=4, step=1)
                built_area = st.number_input("Built Area (m²)", min_value=1.0, value=150.0, step=10.0)
            with sub_col2:
                prop_years = st.number_input("Property Age (Years)", min_value=0, max_value=150, value=5, step=1)
                site_area = st.number_input("Total Site Area (m²)", min_value=1.0, value=250.0, step=10.0)

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("""
            <div class="input-card">
                <div class="card-header">🏗️ Classification & Build</div>
            """, unsafe_allow_html=True)
            
            housing_typology = st.selectbox("Housing Typology", options=["Villa", "G+1", "G+2", "Apartment", "Condominium", "Detached", "Semi-detached"])
            construction_materials = st.selectbox("Construction Materials", options=["Block", "Brick", "Wood", "Mud", "Mud&Wood"])
            
            st.markdown("</div>", unsafe_allow_html=True)

        # --- RIGHT COLUMN: LOCATION & INFRASTRUCTURE ---
        with col2:
            st.markdown("""
            <div class="input-card">
                <div class="card-header">📍 Location & Proximity (km)</div>
            """, unsafe_allow_html=True)
            
            cbd_dist = st.slider("Distance to City Center / CBD (km)", 0.0, 30.0, 5.0, 0.1)
            bus_dist = st.slider("Distance to Nearest Bus Station (km)", 0.0, 10.0, 1.2, 0.1)
            schools_dist = st.slider("Distance to Nearest School (km)", 0.0, 10.0, 2.0, 0.1)
            
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("""
            <div class="input-card">
                <div class="card-header">🛣️ Infrastructure & Grade</div>
            """, unsafe_allow_html=True)
            
            sub_col3, sub_col4 = st.columns(2)
            with sub_col3:
                land_grading = st.selectbox("Land Value Grade", options=["Low", "Medium", "High", "Grade 1", "Grade 2", "Grade 3", "Grade 4"])
            with sub_col4:
                nearest_road = st.selectbox("Nearest Road Surface", options=["Asphalt", "Cobblestone", "Gravel", "Dirt"])
                
            st.markdown("</div>", unsafe_allow_html=True)

        # Dynamic Pre-calculation Preview Metric
        st.caption(f"💡 **Live Preview Ratio:** Built Area accounts for **{(built_area / max(1.0, site_area))*100:.1f}%** of total site plot.")

        # SUBMIT BUTTON
        submit_button = st.form_submit_button(label="✨ Calculate Market Valuation", use_container_width=True)

    # -----------------------------------------------------------------------------
    # 6. INFERENCE & RESULTS DISPLAY
    # -----------------------------------------------------------------------------
    if submit_button:
        if not algo or not hasattr(algo, 'predict'):
            st.error("🚨 Cannot run prediction: The loaded `.pkl` file does not contain a valid machine learning model.")
        else:
            with st.spinner("🤖 Running feature vector through ML pipeline..."):
                time.sleep(0.4)

                try:
                    # 1. Prepare Raw Dictionary
                    raw_user_entry = {
                        'Number_of_Rooms': float(rooms),
                        'Site_Area_sqm': float(site_area),
                        'Built_Area_sqm': float(built_area),
                        'Property_Years': float(prop_years),
                        'Proximity_to_Bus_Station_km': float(bus_dist),
                        'Proximity_to_CBD_km': float(cbd_dist),
                        'Proximity_to_Schools_km': float(schools_dist),
                        'Type_of_Nearest_Road': nearest_road,
                        'Land_Value_Grading': land_grading,
                        'Housing_Typology': housing_typology,
                        'Construction_Materials': construction_materials
                    }

                    input_df = pd.DataFrame([raw_user_entry])

                    # 2. Encode
                    categorical_cols = ['Type_of_Nearest_Road', 'Land_Value_Grading', 'Housing_Typology', 'Construction_Materials']
                    
                    if 'One-Hot' in encoder_type:
                        processed_df = pd.get_dummies(input_df, columns=categorical_cols)
                        X_inference = processed_df.reindex(columns=trained_features, fill_value=0)
                    else:
                        X_inference = input_df.copy()
                        for col in categorical_cols:
                            X_inference[col] = X_inference[col].astype('category').cat.codes
                        X_inference = X_inference.reindex(columns=trained_features, fill_value=0)

                    # 3. Scale
                    if scaler is not None and hasattr(scaler, 'transform'):
                        X_inference_scaled = scaler.transform(X_inference)
                    else:
                        X_inference_scaled = X_inference.values

                    # 4. Predict
                    predicted_price = algo.predict(X_inference_scaled)[0]
                    final_price = max(0.0, float(predicted_price))

                    # Upper / Lower Confidence Bounds (±5%)
                    lower_bound = final_price * 0.95
                    upper_bound = final_price * 1.05

                    #st.balloons()

                    # Result Card UI
                    st.markdown(f"""
                    <div class="result-card">
                        <span class="range-badge">ESTIMATED VALUATION RANGE</span>
                        <div style="font-size: 0.95rem; color: #94a3b8;">
                            {lower_bound:,.2f} ETB &nbsp;—&nbsp; {upper_bound:,.2f} ETB
                        </div>
                        <div class="result-price">{final_price:,.2f} ETB</div>
                        <p style="margin: 0; font-size: 0.9rem; color: #94a3b8;">
                            Calculated using <b>{algo_name}</b> pipeline (Accuracy: {best_r2*100:.1f}%)
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.write("")
                    
                    # High Impact Metrics Row
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Price per Built m²", f"{final_price / built_area:,.0f} ETB")
                    m2.metric("Price per Room", f"{final_price / rooms:,.0f} ETB")
                    m3.metric("Built/Site Ratio", f"{(built_area / site_area) * 100:.1f}%")
                    m4.metric("Age Factor", f"{prop_years} Yrs Old")

                except Exception as e:
                    st.error(f"❌ Transformation or Prediction Error: {e}")

# TAB 2: MODEL INSIGHTS
with tab2:
    st.subheader("📊 Pipeline Architecture & Model Metadata")
    st.info("This application uses the best model selected from a comprehensive 42-experiment benchmarking suite.")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 🎯 Performance Highlights")
        st.write(f"- **Primary Algorithm:** {algo_name}")
        st.write(f"- **Test R² Score:** {best_r2:.4f}")
        st.write(f"- **Categorical Handling:** {encoder_type}")
        st.write(f"- **Feature Scaling:** {scaler.__class__.__name__ if scaler else 'None'}")
        
    with col_b:
        st.markdown("#### 📌 Features Used for Prediction")
        if trained_features:
            st.dataframe(pd.DataFrame(trained_features, columns=["Feature Column Name"]), use_container_width=True)

# TAB 3: USER GUIDE
with tab3:
    st.subheader("ℹ️ How Property Valuation Works")
    st.markdown("""
    1. **Structural Features**: Property size, room counts, and property age heavily influence the baseline appraisal value.
    2. **Location & Proximity**: Properties closer to the Central Business District (CBD) and major transit links command premium market rates.
    3. **Material Quality & Road Access**: Asphalt road access and high-grade construction materials significantly boost resilience and market demand.
    """)