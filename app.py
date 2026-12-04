import streamlit as st
import pickle
import pandas as pd

st.set_page_config(page_title="AsthmaScan", layout="wide")

with open("model.pkl", "rb") as f:
    saved = pickle.load(f)
model_sev = saved['severity']
model_control = saved['control']

sev_map = {1: "Intermittent", 2: "Mild Persistent", 3: "Moderate Persistent", 4: "Severe Persistent"}
control_map = {0: "Controlled", 1: "Uncontrolled"}
treatment_map = {
    1: "SABA reliever inhaler when needed only",
    2: "Low dose daily ICS + SABA",
    3: "ICS + LABA daily",
    4: "High dose ICS + LABA + Specialist follow up, consider biologic therapy"
}
why_map = {
    1: "Low CAT, low SGRQ, good walking distance. Symptoms are rare and mild.",
    2: "Moderate CAT and SGRQ. Symptoms affect daily life but are manageable.",
    3: "High CAT, high SGRQ, low walking distance. Symptoms have strong impact.",
    4: "Very low FVC, very low walking distance, very high CAT. Severe condition."
}

st.title("AsthmaScan - Asthma Severity and Control")
st.write("Enter patient data. The model predicts asthma severity, control level, and suggested treatment.")

col1, col2 = st.columns(2)

with col1:
    st.header("Case Details")
    age = st.slider("AGE", 10, 90, 35)
    pack = st.slider("PackHistory", 0, 120, 10)
    mwt = st.slider("MWT1Best - Walking Distance (m)", 100, 700, 450)
    fvc = st.slider("FVC", 1.0, 5.5, 3.2)
    fvcpred = st.slider("FVCPRED %", 25, 135, 90)
    cat = st.slider("CAT Score", 0, 40, 15)
    had = st.slider("HAD Score", 0, 30, 8)
    sgrq = st.slider("SGRQ", 0.0, 80.0, 30.0)
    gender = st.selectbox("Gender", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
    smoking = st.selectbox("Smoking", [1, 2], format_func=lambda x: "Current Smoker" if x == 1 else "Ex Smoker")
    diabetes = st.selectbox("Diabetes", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    muscular = st.selectbox("Muscular Problems", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    hyper = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    atrial = st.selectbox("Atrial Fib", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    ihd = st.selectbox("IHD", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

with col2:
    st.header("Recommendation")
    data = pd.DataFrame([{
        'AGE': age, 'PackHistory': pack, 'MWT1Best': mwt, 'FVC': fvc, 'FVCPRED': fvcpred,
        'CAT': cat, 'HAD': had, 'SGRQ': sgrq, 'gender': gender, 'smoking': smoking,
        'Diabetes': diabetes, 'muscular': muscular, 'hypertension': hyper,
        'AtrialFib': atrial, 'IHD': ihd
    }])
    sev = model_sev.predict(data)[0]
    sev_proba = model_sev.predict_proba(data)[0]
    control = model_control.predict(data)[0]
    control_proba = model_control.predict_proba(data)[0]
    st.success(f"### Asthma Severity: {sev_map[sev]}")
    st.write(f"Confidence: {max(sev_proba)*100:.1f}%")
    if control == 1:
        st.error(f"### Control: {control_map[control]}")
    else:
        st.success(f"### Control: {control_map[control]}")
    st.write(f"Probability of Uncontrolled: {control_proba[1]*100:.1f}%")
    st.subheader("Why This Choice?")
    st.write(f"- {why_map[sev]}")
    st.write(f"- CAT = {cat}, SGRQ = {sgrq}, Walking Distance = {mwt} m")
    st.subheader("Suggested Treatment Plan")
    st.info(treatment_map[sev])
    st.subheader("Alternative Probabilities")
    for i, p in enumerate(sev_proba):
        st.write(f"{sev_map[i+1]}: {p*100:.1f}%")
        st.progress(float(p))