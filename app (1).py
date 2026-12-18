
import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px

from io import BytesIO
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table
)
from reportlab.lib.styles import getSampleStyleSheet


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CyberSentinel AI",
    page_icon="🛡️",
    layout="wide"
)


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.main {
    background-color: #0b1120;
}
[data-testid="stMetric"] {
    background-color: #17243a;
    padding: 18px;
    border-radius: 12px;
}
h1, h2, h3 {
    color: #55b8ff;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.title("🛡️ CyberSentinel AI")

st.subheader(
    "Advanced AI-Powered Network Threat Detection"
)

st.caption(
    "Machine Learning | Network Security | Threat Analytics"
)

st.info(
    "Upload NSL-KDD network traffic data to analyse "
    "and classify network records."
)


# ---------------- MODEL LOADING ----------------

MODEL_PATH = "cybersentinel_model_v2.pkl"

if not os.path.exists(MODEL_PATH):
    st.error(
        "V2 trained model file not found. "
        "Please upload cybersentinel_model_v2.pkl "
        "to your GitHub repository."
    )
    st.stop()

try:
    saved = joblib.load(MODEL_PATH)

    model = saved["model"]
    features = saved["features"]
    threshold = float(saved.get("threshold", 0.5))

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ---------------- DATASET FEATURES ----------------

columns = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]


# ---------------- SIDEBAR ----------------

st.sidebar.title("🛡️ Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Security Overview",
        "Threat Detection",
        "Traffic Analytics",
        "AI Insights",
        "Model Information"
    ]
)

st.sidebar.divider()

st.sidebar.success("V2 ML Model Loaded")

st.sidebar.caption(
    "CyberSentinel AI v2.0"
)

st.sidebar.caption(
    f"Detection threshold: {threshold:.2f}"
)


# ---------------- SESSION STATE ----------------

if "results" not in st.session_state:
    st.session_state.results = None


# ---------------- FILE UPLOAD ----------------

st.header("Network Traffic Analysis")

uploaded_files = st.file_uploader(
    "Upload NSL-KDD CSV files",
    type=["csv"],
    accept_multiple_files=True
)


if uploaded_files:

    all_results = []
    errors = []

    for uploaded in uploaded_files:

        try:
            uploaded.seek(0)

            data = pd.read_csv(
                uploaded,
                header=None
            )

            # NSL-KDD has 41 input features,
            # followed by label and difficulty.
            if data.shape[1] == 43:
                data = data.iloc[:, :41]

            if data.shape[1] != 41:
                errors.append(
                    f"{uploaded.name}: Expected 41 or 43 columns."
                )
                continue

            data.columns = columns

            # Convert categorical columns into dummy variables.
            processed = pd.get_dummies(
                data,
                columns=[
                    "protocol_type",
                    "service",
                    "flag"
                ]
            )

            # Match the exact feature columns used in training.
            processed = processed.reindex(
                columns=features,
                fill_value=0
            )

            # ---------------- V2 PREDICTION ----------------

            if not hasattr(model, "predict_proba"):
                errors.append(
                    f"{uploaded.name}: Model does not support "
                    "probability predictions."
                )
                continue

            probabilities = model.predict_proba(
                processed
            )

            if 1 not in list(model.classes_):
                errors.append(
                    f"{uploaded.name}: Attack class 1 not found "
                    "in the model."
                )
                continue

            attack_index = list(
                model.classes_
            ).index(1)

            attack_probability = probabilities[
                :, attack_index
            ]

            predictions = (
                attack_probability >= threshold
            ).astype(int)

            results = data.copy()

            # Convert model predictions into labels.
            results["Prediction"] = [
                "Normal" if value == 0 else "Suspicious"
                for value in predictions
            ]

            # Confidence of the predicted class.
            results["Model Confidence"] = [
                (1 - probability) * 100
                if prediction == 0
                else probability * 100

                for prediction, probability
                in zip(predictions, attack_probability)
            ]

            results["Model Confidence"] = (
                results["Model Confidence"].round(2)
            )

            results.insert(
                0,
                "Source File",
                uploaded.name
            )

            all_results.append(results)

        except Exception as error:

            errors.append(
                f"{uploaded.name}: {str(error)}"
            )

    for error in errors:
        st.error(error)

    if all_results:

        final_results = pd.concat(
            all_results,
            ignore_index=True
        )

        st.session_state.results = final_results

        st.success(
            f"Successfully analysed {len(all_results)} file(s)."
        )


# ---------------- DISPLAY RESULTS ----------------

if st.session_state.results is not None:

    results = st.session_state.results

    normal = int(
        (results["Prediction"] == "Normal").sum()
    )

    suspicious = int(
        (results["Prediction"] == "Suspicious").sum()
    )

    total = len(results)

    detection_rate = (
        suspicious / total * 100 if total else 0
    )


    # ---------------- THREAT SEVERITY ----------------

    def severity(row):

        if row["Prediction"] == "Normal":
            return "Normal"

        confidence = row["Model Confidence"]

        if pd.isna(confidence):
            return "Unrated"

        if confidence >= 90:
            return "High"

        if confidence >= 70:
            return "Medium"

        return "Low"


    results["Threat Severity"] = results.apply(
        severity,
        axis=1
    )


    # ---------------- SECURITY OVERVIEW ----------------

    if page == "Security Overview":

        st.header("📊 Security Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            total
        )

        col2.metric(
            "Normal Traffic",
            normal
        )

        col3.metric(
            "Suspicious Traffic",
            suspicious
        )

        col4.metric(
            "Suspicious Rate",
            f"{detection_rate:.2f}%"
        )

        st.divider()

        st.subheader("Traffic Classification")

        chart_data = pd.DataFrame({
            "Category": [
                "Normal",
                "Suspicious"
            ],
            "Records": [
                normal,
                suspicious
            ]
        })

        fig = px.pie(
            chart_data,
            names="Category",
            values="Records",
            hole=0.55,
            title="Network Traffic Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Threat Severity")

        severity_data = (
            results["Threat Severity"]
            .value_counts()
            .reset_index()
        )

        severity_data.columns = [
            "Severity",
            "Records"
        ]

        fig2 = px.bar(
            severity_data,
            x="Severity",
            y="Records",
            title="Threat Severity Distribution"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )


    # ---------------- THREAT DETECTION ----------------

    elif page == "Threat Detection":

        st.header("🚨 Threat Detection Centre")

        st.metric(
            "Suspicious Network Records",
            suspicious
        )

        suspicious_data = results[
            results["Prediction"] == "Suspicious"
        ]

        if len(suspicious_data) > 0:

            st.warning(
                "Suspicious network activity detected. "
                "Review these records."
            )

            st.dataframe(
                suspicious_data,
                use_container_width=True
            )

        else:

            st.success(
                "No suspicious records were identified."
            )

        st.subheader("Severity Classification")

        st.dataframe(
            results[
                [
                    "Source File",
                    "Prediction",
                    "Threat Severity",
                    "Model Confidence"
                ]
            ],
            use_container_width=True
        )


    # ---------------- TRAFFIC ANALYTICS ----------------

    elif page == "Traffic Analytics":

        st.header("📈 Network Traffic Analytics")

        st.subheader("Protocol Distribution")

        protocol_data = (
            results["protocol_type"]
            .value_counts()
            .reset_index()
        )

        protocol_data.columns = [
            "Protocol",
            "Records"
        ]

        fig = px.bar(
            protocol_data,
            x="Protocol",
            y="Records",
            title="Network Protocol Analysis"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Source File Analysis")

        file_data = (
            results.groupby(
                ["Source File", "Prediction"]
            )
            .size()
            .reset_index(name="Records")
        )

        fig2 = px.bar(
            file_data,
            x="Source File",
            y="Records",
            color="Prediction",
            barmode="group"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        st.subheader("Network Data Preview")

        st.dataframe(
            results,
            use_container_width=True
        )


    # ---------------- AI INSIGHTS ----------------

    elif page == "AI Insights":

        st.header("🧠 AI Model Insights")

        st.write(
            "This section displays information about "
            "the trained machine learning model."
        )

        st.subheader("Prediction Confidence")

        confidence_data = (
            results["Model Confidence"].dropna()
        )

        if len(confidence_data) > 0:

            st.metric(
                "Average Confidence",
                f"{confidence_data.mean():.2f}%"
            )

            fig = px.histogram(
                confidence_data,
                nbins=20,
                title="Model Confidence Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Important Model Features")

        if hasattr(model, "feature_importances_"):

            importance = pd.DataFrame({
                "Feature": features,
                "Importance": model.feature_importances_
            })

            importance = importance.sort_values(
                "Importance",
                ascending=False
            ).head(15)

            fig = px.bar(
                importance.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 15 Model Features"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "This model does not expose feature_importances_."
            )

        st.caption(
            "Confidence is not the same as model accuracy. "
            "Feature importance shows global model behaviour, "
            "not the reason for an individual prediction."
        )


    # ---------------- MODEL INFORMATION ----------------

    elif page == "Model Information":

        st.header("🤖 Model Information")

        st.write(
            "Model file: cybersentinel_model_v2.pkl"
        )

        st.write(
            "Algorithm: Random Forest Classifier"
        )

        st.write(
            "Number of Trees: 150"
        )

        st.write(
            "Input Feature Count:",
            len(features)
        )

        st.write(
            "Attack Detection Threshold:",
            threshold
        )

        st.write(
            "Training Dataset: NSL-KDD"
        )

        if hasattr(model, "classes_"):

            st.write(
                "Model Classes:",
                str(model.classes_)
            )

        st.subheader("V2 Test Performance")

        col1, col2 = st.columns(2)

        col1.metric(
            "Test Accuracy",
            "80.19%"
        )

        col2.metric(
            "Attack Precision",
            "96.95%"
        )

        col3, col4 = st.columns(2)

        col3.metric(
            "Attack Recall",
            "67.31%"
        )

        col4.metric(
            "Attack F1-Score",
            "79.46%"
        )

        st.info(
            "These metrics are from the separate NSL-KDD test "
            "dataset. They do not guarantee the same performance "
            "on live network traffic or other datasets."
        )

        st.subheader("Model Input Features")

        st.write(features)


    # ---------------- DOWNLOAD REPORTS ----------------

    st.divider()

    st.header("📥 Download Security Reports")

    # ---------------- CSV REPORT ----------------

    csv_data = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download CSV Report",
        data=csv_data,
        file_name="cybersentinel_report.csv",
        mime="text/csv"
    )


    # ---------------- PDF REPORT ----------------

    def create_pdf():

        buffer = BytesIO()

        document = SimpleDocTemplate(
            buffer,
            pagesize=A4
        )

        styles = getSampleStyleSheet()

        elements = []

        elements.append(
            Paragraph(
                "CyberSentinel AI - Security Report",
                styles["Title"]
            )
        )

        elements.append(
            Spacer(1, 20)
        )

        elements.append(
            Paragraph(
                "Generated: " + datetime.now().strftime(
                    "%d-%m-%Y %H:%M"
                ),
                styles["Normal"]
            )
        )

        elements.append(
            Spacer(1, 20)
        )

        table_data = [
            ["Metric", "Value"],
            ["Total Records", str(total)],
            ["Normal Traffic", str(normal)],
            ["Suspicious Traffic", str(suspicious)],
            [
                "Suspicious Rate",
                f"{detection_rate:.2f}%"
            ],
            [
                "Model",
                "Random Forest V2"
            ],
            [
                "Detection Threshold",
                str(threshold)
            ]
        ]

        elements.append(
            Table(table_data)
        )

        elements.append(
            Spacer(1, 20)
        )

        elements.append(
            Paragraph(
                "This report contains predictions produced "
                "by an educational machine learning system. "
                "Independent verification is required.",
                styles["Normal"]
            )
        )

        document.build(elements)

        buffer.seek(0)

        return buffer.getvalue()


    st.download_button(
        "Download PDF Security Report",
        data=create_pdf(),
        file_name="cybersentinel_security_report.pdf",
        mime="application/pdf"
    )


else:

    st.info(
        "Upload one or multiple NSL-KDD CSV files "
        "to begin network threat analysis."
    )

    st.markdown("""
    ### Available Modules

    - Security Overview
    - Threat Detection
    - Traffic Analytics
    - AI Insights
    - Model Information
    """)


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "CyberSentinel AI 2.0 | Educational Network "
    "Intrusion Detection System | ML-based analysis"
)
