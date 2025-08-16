import streamlit as st
import numpy as np
import joblib
import json
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ================================
# Custom CSS Styling
# ================================
st.set_page_config(page_title="Hospital Stay Predictor", page_icon="🏥", layout="wide")

st.markdown("""
<style>
    .main {background-color: #f0f2f6;}
    h1 {color: #1a73e8;}
    .stSelectbox, .stNumberInput {border-radius: 5px;}
    .stButton>button {background-color: #1a73e8; color: white; border-radius: 5px;}
    .stButton>button:hover {background-color: #1557b0;}
    .prediction-box {padding: 20px; border-radius: 10px; margin-top: 20px;}
</style>
""", unsafe_allow_html=True)

# ================================
# User Authentication
# ================================
USER_DB = "users.json"

if not os.path.exists(USER_DB):
    with open(USER_DB, "w") as f:
        json.dump({}, f)

def load_users():
    with open(USER_DB, "r") as f:
        return json.load(f)

def save_user(username, password):
    users = load_users()
    users[username] = password
    with open(USER_DB, "w") as f:
        json.dump(users, f)

def authenticate(username, password):
    users = load_users()
    return users.get(username) == password

# ================================
# Model Loading
# ================================
@st.cache_resource
def load_model():
    return joblib.load('new-model.pkl')

model = load_model()

# ================================
# Preprocessing
# ================================
def preprocess_input(department, ward_type, ward_facility, admission_type, severity, visitors, age, deposit):
    label_encoders = {
        "Department": LabelEncoder().fit(['gynecology', 'anesthesia', 'radiotherapy', 'TB & Chest disease', 'surgery']),
        "Ward_Type": LabelEncoder().fit(['R', 'S', 'Q', 'P', 'T', 'U']),
        "Ward_Facility_Code": LabelEncoder().fit(['F', 'E', 'D', 'B', 'A', 'C']),
        "Type of Admission": LabelEncoder().fit(['Emergency', 'Trauma', 'Urgent']),
        "Severity of Illness": LabelEncoder().fit(['Minor', 'Moderate', 'Extreme'])
    }
    
    department = label_encoders["Department"].transform([department])[0]
    ward_type = label_encoders["Ward_Type"].transform([ward_type])[0]
    ward_facility = label_encoders["Ward_Facility_Code"].transform([ward_facility])[0]
    admission_type = label_encoders["Type of Admission"].transform([admission_type])[0]
    severity = label_encoders["Severity of Illness"].transform([severity])[0]
    
    age_bins = {
        '0-10': 0, '11-20': 1, '21-30': 2, '31-40': 3,
        '41-50': 4, '51-60': 5, '61-70': 6, 
        '71-80': 7, '81-90': 8, '91-100': 9
    }
    age_bin = next(value for key, value in age_bins.items() 
                   if int(age) in range(int(key.split('-')[0]), int(key.split('-')[1]) + 1))
    
    scaler = StandardScaler()
    visitors_scaled = scaler.fit_transform([[visitors]])[0][0]
    deposit_scaled = scaler.fit_transform([[deposit]])[0][0]
    
    return np.array([department, ward_type, ward_facility, admission_type, 
                    severity, visitors_scaled, age_bin, deposit_scaled]).reshape(1, -1)

# ================================
# UI Components
# ================================
def main():
    st.title("🏥 Hospital Stay Duration Predictor")
    st.markdown("Predict patient hospitalization duration based on admission details")

    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False

    if not st.session_state["logged_in"]:
        auth_col1, auth_col2 = st.columns([1, 2])
        with auth_col1:
            st.image("https://cdn-icons-png.flaticon.com/512/2037/2037141.png", width=150)
        with auth_col2:
            choice = st.radio("Select Option", ["Login", "Sign Up"], horizontal=True)
            username = st.text_input("👤 Username")
            password = st.text_input("🔑 Password", type="password")

            if choice == "Sign Up":
                if st.button("Create Account"):
                    if username and password:
                        save_user(username, password)
                        st.success("Account created! Please login.")
                    else:
                        st.error("Please enter a username and password")
            elif choice == "Login":
                if st.button("Access System"):
                    if authenticate(username, password):
                        st.session_state["logged_in"] = True
                        st.session_state["username"] = username
                        st.rerun()
                    else:
                        st.error("Invalid credentials")
        return

    # Logged-in UI
    st.write(f"Welcome, Dr. {st.session_state['username']}! 👨⚕️")
    if st.button("Logout", key="logout"):
        st.session_state["logged_in"] = False
        st.session_state["username"] = ""
        st.rerun()

    with st.form("patient_form"):
        st.subheader("Patient Admission Details")
        
        col1, col2 = st.columns(2)
        with col1:
            department = st.selectbox("Department", ['gynecology', 'anesthesia', 'radiotherapy', 
                                                   'TB & Chest disease', 'surgery'], 
                                    help="Select medical department")
            ward_type = st.selectbox("Ward Type", ['R', 'S', 'Q', 'P', 'T', 'U'],
                                   format_func=lambda x: f"Ward {x}")
            age = st.number_input("Patient Age", min_value=0, max_value=100, value=30,
                                help="Enter patient's age in years")
            
        with col2:
            admission_type = st.selectbox("Admission Type", ['Emergency', 'Trauma', 'Urgent'],
                                        format_func=lambda x: f"🚨 {x}" if x == 'Emergency' else x)
            severity = st.selectbox("Illness Severity", ['Minor', 'Moderate', 'Extreme'],
                                  format_func=lambda x: f"{x} ⚠️" if x == 'Extreme' else x)
            deposit = st.number_input("Admission Deposit ($)", min_value=0.0, value=5000.0, step=100.0,
                                    format="%.2f")

        st.subheader("Additional Information")
        col3, col4, col5 = st.columns(3)
        with col3:
            ward_facility = st.selectbox("Facility Code", ['F', 'E', 'D', 'B', 'A', 'C'],
                                       help="Ward facility classification")
        with col4:
            visitors = st.number_input("Visitor Count", min_value=0, max_value=50, value=1,
                                     help="Number of accompanying visitors")
        with col5:
            st.write("")  # Spacer
        
        submit = st.form_submit_button("Predict Stay Duration", type="primary")

    if submit:
        with st.spinner("Analyzing patient data..."):
            try:
                processed_input = preprocess_input(
                    department, ward_type, ward_facility, 
                    admission_type, severity, visitors, age, deposit
                )
                prediction = int(model.predict(processed_input)[0])
                
                stay_mapping = {
                    0: '0-10 days', 1: '11-20 days', 2: '21-30 days',
                    3: '31-40 days', 4: '41-50 days', 5: '51-60 days',
                    6: '61-70 days', 7: '71-80 days', 8: '81-90 days',
                    9: '91-100 days', 10: 'More than 100 Days'
                }

                # Add this dictionary for care recommendations
                care_recommendations = {
                    '0-10 days': {
                        'color': '#2ecc71',  # Green
                        'text': "Short Stay Protocol:\n- Prioritize rapid assessment\n- Initiate early discharge planning\n- Basic monitoring (q4h vitals)\n- Standard nursing care"
                    },
                    '11-20 days': {
                        'color': '#f1c40f',  # Yellow
                        'text': "Moderate Stay Protocol:\n- Comprehensive care plan\n- Daily specialist review\n- Physical therapy consult\n- Psychosocial assessment"
                    },
                    '21-30 days': {
                        'color': '#e67e22',  # Orange
                        'text': "Extended Care Protocol:\n- Multidisciplinary team approach\n- Twice-weekly care conferences\n- Advanced imaging review\n- Family care meetings"
                    },
                    '31-40 days': {
                        'color': '#e74c3c',  # Red
                        'text': "Complex Care Protocol:\n- ICU step-down planning\n- Nutritional specialist consult\n- Daily rehabilitation therapy\n- Palliative care evaluation"
                    },
                    '41-50 days': {
                        'color': '#c0392b',  # Dark Red
                        'text': "Long-Term Management:\n- Weekly interdisciplinary review\n- Home care preparation\n- Medical equipment ordering\n- Insurance coordination"
                    },
                    '51-60 days': {
                        'color': '#8e44ad',  # Purple
                        'text': "Chronic Care Protocol:\n- Specialty service coordination\n- Family training programs\n- Environmental modification planning\n- Long-term outcome goals"
                    },
                    'More than 100 Days': {
                        'color': '#2c3e50',  # Dark Grey
                        'text': "Permanent Care Protocol:\n- Chronic disease management\n- Monthly care team reviews\n- Home health services setup\n- Long-term facility transition"
                    }
                }

                                
                
                prediction_text = stay_mapping.get(prediction, 'Unknown duration')
                recommendation = care_recommendations.get(prediction_text, {})

                # Prediction Display
                st.markdown(f"""
                <div class="prediction-box" style="background-color: {recommendation.get('color', '#1a73e8')};">
                    <h3 style="color: white; text-align: center;">
                        🏨 Predicted Hospital Stay: {prediction_text}
                    </h3>
                </div>
                """, unsafe_allow_html=True)

                # Care Recommendations
                st.subheader("Clinical Recommendations")
                st.markdown(f"""
                <div style="padding: 15px; border-radius: 10px; 
                            background-color: {recommendation.get('color', '#f0f0f0')}20;
                            border-left: 4px solid {recommendation.get('color', '#1a73e8')};
                            margin: 10px 0;">
                    <pre style="white-space: pre-wrap; font-family: sans-serif;">
                    {recommendation.get('text', 'No specific recommendations available')}
                    </pre>
                </div>
                """, unsafe_allow_html=True)

                # Resource Planning
                if prediction >= 7:  # 71-80 days and above
                    st.warning("""
                    **Resource Management Alert:**
                    - Consider long-term care facility referral
                    - Initiate insurance pre-authorization
                    - Schedule family conference
                    - Order durable medical equipment
                    """)
                elif prediction >= 3:  # 31-40 days and above
                    st.info("""
                    **Extended Stay Considerations:**
                    - Review rehabilitation progress
                    - Assess social support needs
                    - Update discharge plan
                    - Monitor for hospital-acquired complications
                    """)
                                
            except Exception as e:
                st.error(f"Error processing request: {str(e)}")

if __name__ == "__main__":
    main()