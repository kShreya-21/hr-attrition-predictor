import streamlit as st
import pickle
import numpy as np
import plotly.graph_objects as go

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="HR Retention Oracle Pro", page_icon="🏢", layout="wide")

# --- 2. CUSTOM CSS INJECTION ---
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stButton>button {
        background-color: #0F172A;
        color: white;
        border-radius: 8px;
        height: 50px;
        font-weight: bold;
        font-size: 18px;
        border: 2px solid #334155;
        transition: all 0.3s ease-in-out;
    }
    .stButton>button:hover {
        background-color: #1E293B;
        border-color: #64748B;
        transform: scale(1.02);
    }
    .metric-card {
        background-color: #1E293B;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# --- 3. LOAD THE AI MODELS ---
@st.cache_resource
def load_ai():
    # Make sure these match the files you saved from your notebook
    model = pickle.load(open('final_xgb_model.pkl', 'rb'))
    scaler = pickle.load(open('final_scaler.pkl', 'rb'))
    return model, scaler

model, scaler = load_ai()

# --- 4. SIDEBAR (USER INPUTS) ---
with st.sidebar:
    st.title("⚙️ Profile Configurator")
    st.markdown("Adjust parameters to simulate employee profiles.")
    
    st.subheader("Demographics & Pay")
    age = st.slider("Age", 18, 65, 30)
    income = st.slider("Monthly Income (₹)", 1000, 25000, 4500, step=500)
    
    st.subheader("Tenure & Engagement")
    total_years = st.slider("Total Industry Years", 0, 40, 6)
    company_years = st.slider("Years at Company", 0, 40, 3)
    years_no_promo = st.slider("Years Since Promotion", 0, 15, 3)

# --- 5. MAIN DASHBOARD AREA ---
st.title("🏢 Enterprise HR Retention Analytics")
st.markdown("### Predictive Attrition & Financial Impact Engine")
st.write("This advanced XGBoost deployment not only predicts flight risk but calculates the exact financial impact of employee turnover, enabling data-driven HR interventions.")

st.divider()

# --- 6. LIVE PREDICTION LOGIC ---
employee_data = np.array([[age, income, total_years, company_years, years_no_promo]])
scaled_data = scaler.transform(employee_data)

prediction = model.predict(scaled_data)[0]
probabilities = model.predict_proba(scaled_data)[0]
risk_score = probabilities[1] * 100

# --- 7. UNIQUE FEATURE: FINANCIAL IMPACT CALCULATION ---
# HR standard: Replacing an employee costs roughly 33% to 50% of their annual salary
annual_salary = income * 12
replacement_cost_estimate = annual_salary * 0.40 

col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("### Risk Probability")
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = risk_score,
        number = {'suffix': "%", 'font': {'size': 50, 'color': '#E74C3C' if risk_score > 50 else '#2ECC71'}},
        domain = {'x': [0, 1], 'y': [0, 1]},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': "rgba(0,0,0,0)"},
            'steps': [
                {'range': [0, 35], 'color': "rgba(46, 204, 113, 0.3)"},   # Safe
                {'range': [35, 65], 'color': "rgba(241, 196, 15, 0.4)"},  # Warning
                {'range': [65, 100], 'color': "rgba(231, 76, 60, 0.5)"}   # Danger
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': risk_score
            }
        }
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"}, height=350, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # UNIQUE SECTION: Explainable AI (Heuristics for the UI)
    st.markdown("### 🔍 Model Insights: Key Risk Drivers")
    if risk_score > 35:
        if income < 5000:
            st.error(f"📉 **Compensation Gap:** Salary (₹{income}/mo) is a primary driver for attrition at this age/experience level.")
        if years_no_promo >= 3:
            st.warning(f"⏳ **Career Stagnation:** {years_no_promo} years without a title change heavily correlates with leaving.")
        if (total_years - company_years) > 5 and company_years < 3:
            st.info("🏃 **Flighty Profile:** Employee has extensive outside experience but low current tenure, indicating a higher willingness to switch jobs.")
    else:
        st.success("🌟 Profile indicates strong stability. High income-to-tenure ratio acting as an anchor.")

with col2:
    st.markdown("### 💰 Financial Risk Assessment")
    
    # Custom HTML Card for Financials
    st.markdown(f"""
        <div class="metric-card">
            <h4 style="margin:0; color:#94A3B8;">Estimated Replacement Cost</h4>
            <h1 style="margin:10px 0; color:#F87171;">₹{replacement_cost_estimate:,.2f}</h1>
            <p style="margin:0; font-size:14px; color:#CBD5E1;">
            *Calculated at 40% of annualized salary (₹{annual_salary:,.2f}) covering recruitment, onboarding, and lost productivity.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.write("")
    
    if prediction == 1 or risk_score > 50:
        st.error("🚨 **ACTION REQUIRED:** High probability of losing this asset.")
        
        st.markdown("### 🛠️ Retention Sandbox")
        st.write("Simulate the financial impact of HR interventions.")
        
        sim_raise = st.slider("Simulate Monthly Salary Increase (₹)", 0, 5000, 0, step=250)
        sim_promo = st.checkbox("Grant Promotion (Resets Stagnation)")
        
        new_income = income + sim_raise
        new_promo = 0 if sim_promo else years_no_promo
        
        sim_data = np.array([[age, new_income, total_years, company_years, new_promo]])
        sim_scaled = scaler.transform(sim_data)
        sim_risk = model.predict_proba(sim_scaled)[0][1] * 100
        
        annual_raise_cost = sim_raise * 12
        net_savings = replacement_cost_estimate - annual_raise_cost
        
        st.metric(
            label="Simulated Risk Score", 
            value=f"{sim_risk:.1f}%", 
            delta=f"{sim_risk - risk_score:.1f}%", 
            delta_color="inverse"
        )
        
        if sim_raise > 0:
            if net_savings > 0:
                st.success(f"**ROI Positive:** Giving a ₹{annual_raise_cost:,.0f}/yr raise saves the company **₹{net_savings:,.0f}** in potential replacement costs.")
            else:
                st.warning(f"**ROI Negative:** The raise (₹{annual_raise_cost:,.0f}/yr) costs more than replacing the employee (₹{replacement_cost_estimate:,.0f}).")
    else:
        st.success("✅ No immediate retention interventions required. Employee represents stable organizational capital.")

st.divider()
st.caption("Developed for Project 4 | Backend: XGBoost Classifier & Scikit-Learn | Frontend: Streamlit & Plotly")