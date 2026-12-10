import os, json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="DETECTRA | UPI Fraud Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ DETECTRA")
st.caption("Intelligent UPI Fraud Detection & Prevention — academic prototype")
st.warning("Academic demonstration only. Uses synthetic data; not connected to UPI, NPCI, banks or payment networks.")

import subprocess

required = ["models/logistic_regression.joblib", "models/decision_tree.joblib",
            "models/random_forest.joblib", "models/isolation_forest.joblib",
            "models/metrics.json"]

# Auto-retrain if models are missing OR if we are on Streamlit Cloud (to fix version mismatch)
if not all(os.path.exists(p) for p in required) or os.environ.get("STREAMLIT_SERVER_PORT"):
    st.info("Setting up models for the first time... This takes 10 seconds.")
    with st.spinner("Training models..."):
        # Generate data if missing
        if not os.path.exists("data/transactions.csv"):
            subprocess.run(["python", "generate_data.py"], check=True)
        # Train models
        subprocess.run(["python", "train_model.py"], check=True)
    st.rerun() # Refresh the page once training is done

with open("models/metrics.json") as f:
    metrics = json.load(f)

page = st.sidebar.radio("Navigation", ["Dashboard", "Analyse Transaction", "Model Performance", "Transaction History"])

if "history" not in st.session_state:
    st.session_state.history = []

if page == "Dashboard":
    st.subheader("System overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithms", "4")
    c2.metric("Analysed in this session", len(st.session_state.history))
    c3.metric("Data type", "Synthetic demo")
    st.markdown("### Detection workflow")
    st.write("Transaction input → feature extraction → ML model → risk assessment → review / alert.")
    st.info("Use the Analyse Transaction page to test a transaction. Use Model Performance to compare the four algorithms.")

elif page == "Analyse Transaction":
    st.subheader("Analyse a UPI-style transaction")
    left, right = st.columns(2)
    with left:
        amount = st.number_input("Transaction amount (₹)", min_value=1.0, max_value=2000000.0, value=49500.0, step=500.0)
        usual = st.number_input("User's usual transaction amount (₹)", min_value=1.0, value=4000.0, step=100.0)
        txn_time = st.time_input("Transaction time")
    with right:
        count = st.number_input("Transactions in last 10 minutes", min_value=0, max_value=100, value=6)
        new_payee = st.selectbox("New payee?", ["Yes", "No"])
        new_device = st.selectbox("New device?", ["Yes", "No"])
        model_name = st.selectbox("Select model", ["Random Forest", "Logistic Regression", "Decision Tree", "Isolation Forest"])

    amount_ratio = amount / usual
    odd_hour = int(txn_time.hour < 5)
    row = pd.DataFrame([{
        "amount": amount,
        "amount_ratio": amount_ratio,
        "odd_hour": odd_hour,
        "txn_count_10min": count,
        "new_payee": int(new_payee == "Yes"),
        "new_device": int(new_device == "Yes")
    }])

    st.caption(f"Derived amount ratio: {amount_ratio:.2f}× | Odd hour flag: {'Yes' if odd_hour else 'No'}")
    if st.button("Analyse transaction", type="primary"):
        if model_name == "Isolation Forest":
            model = joblib.load("models/isolation_forest.joblib")
            anomaly = int(model.predict(row)[0] == -1)
            score = float(-model.score_samples(row)[0])
            # The anomaly score is not a fraud probability.
            risk = "HIGH" if anomaly else "LOW"
            explanation = "Isolation Forest flagged this transaction as unusual." if anomaly else "Isolation Forest did not flag this transaction as an outlier."
            display_score = f"Anomaly score: {score:.4f} (higher means more unusual)"
        else:
            model_file = "models/" + model_name.lower().replace(" ", "_") + ".joblib"
            model = joblib.load(model_file)
            score = float(model.predict_proba(row)[0, 1])
            if score >= 0.70:
                risk = "HIGH"
            elif score >= 0.35:
                risk = "MEDIUM"
            else:
                risk = "LOW"
            display_score = f"Estimated model fraud score: {score*100:.1f}%"
            explanation = "Model output based on the selected transaction features. This is a model score, not a verified finding."
        st.session_state.history.append({
            "transaction_id": f"DEMO-{len(st.session_state.history)+1:03d}",
            "amount": amount, "model": model_name, "risk": risk,
            "score": display_score
        })
        if risk == "HIGH":
            st.error(f"HIGH RISK — Fraud alert\n\n{display_score}\n\n{explanation}")
        elif risk == "MEDIUM":
            st.warning(f"MEDIUM RISK — Send for review\n\n{display_score}\n\n{explanation}")
        else:
            st.success(f"LOW RISK — No alert from this model\n\n{display_score}\n\n{explanation}")
        st.caption("Risk bands are illustrative thresholds for this student prototype. They are not bank or NPCI rules.")

elif page == "Model Performance":
    st.subheader("Model comparison")
    rows = []
    for name, m in metrics.items():
        rows.append({"Model": name, "Accuracy": m["accuracy"], "Precision": m["precision"],
                     "Recall": m["recall"], "F1-score": m["f1"]})
    perf = pd.DataFrame(rows)
    st.dataframe(perf, use_container_width=True, hide_index=True)
    metric_choice = st.selectbox("Visualise metric", ["Precision", "Recall", "F1-score", "Accuracy"])
    col = metric_choice.lower().replace("-", "")
    chart = px.bar(perf, x="Model", y=metric_choice, title=f"{metric_choice} by model", range_y=[0,1])
    st.plotly_chart(chart, use_container_width=True)
    chosen = st.selectbox("View confusion matrix", list(metrics.keys()))
    cm = np.array(metrics[chosen]["confusion_matrix"])
    st.write("Rows = actual class [legitimate, fraud]; columns = predicted class [legitimate, fraud].")
    st.dataframe(pd.DataFrame(cm, index=["Actual legitimate", "Actual fraud"],
                              columns=["Predicted legitimate", "Predicted fraud"]), use_container_width=True)

elif page == "Transaction History":
    st.subheader("Transactions analysed in this session")
    if st.session_state.history:
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, use_container_width=True, hide_index=True)
        st.download_button("Download session history CSV", hist.to_csv(index=False), "detectra_history.csv", "text/csv")
    else:
        st.info("No transactions analysed yet. Visit Analyse Transaction to create demo records.")
