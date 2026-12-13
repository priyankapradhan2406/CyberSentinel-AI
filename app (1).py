
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="CyberSentinel AI",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ CyberSentinel AI")
st.subheader("Intelligent Network Threat Detection")

st.write(
    "AI-powered network traffic classification "
    "using Machine Learning."
)

# Load trained model
MODEL_PATH = "cybersentinel_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Trained model file not found.")
    st.stop()

try:
    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    features = saved["features"]
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

# Network dataset feature names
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

st.divider()

st.header("Upload Network Traffic Data")

uploaded_files = st.file_uploader(
    "Upload one or multiple headerless NSL-KDD CSV files",
    type=["csv"],
    accept_multiple_files=True
)

if uploaded_files:

    all_results = []
    errors = []

    for uploaded in uploaded_files:

        try:
            data = pd.read_csv(uploaded, header=None)

            # Accept 41 features or 43 columns
            if data.shape[1] == 43:
                data = data.iloc[:, :41]

            if data.shape[1] != 41:
                errors.append(
                    f"{uploaded.name}: Invalid number of columns."
                )
                continue

            data.columns = columns

            # Convert categorical features
            processed = pd.get_dummies(
                data,
                columns=["protocol_type", "service", "flag"]
            )

            # Match training features
            processed = processed.reindex(
                columns=features,
                fill_value=0
            )

            predictions = model.predict(processed)

            results = data.copy()

            results["Prediction"] = [
                "Normal" if value == 0 else "Suspicious"
                for value in predictions
            ]

            if hasattr(model, "predict_proba"):
                confidence = model.predict_proba(
                    processed
                ).max(axis=1)

                results["Model Confidence"] = (
                    confidence * 100
                ).round(2)

            results.insert(
                0, "Source File", uploaded.name
            )

            all_results.append(results)

        except Exception as error:
            errors.append(
                f"{uploaded.name}: {str(error)}"
            )

    # Display errors if any
    for error in errors:
        st.error(error)

    if all_results:

        final_results = pd.concat(
            all_results,
            ignore_index=True
        )

        normal = int(
            (final_results["Prediction"] == "Normal").sum()
        )

        suspicious = int(
            (final_results["Prediction"] == "Suspicious").sum()
        )

        st.success(
            f"Successfully analysed {len(all_results)} file(s)!"
        )

        st.divider()
        st.header("Threat Detection Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records", len(final_results)
        )

        col2.metric(
            "Normal Traffic", normal
        )

        col3.metric(
            "Suspicious Traffic", suspicious
        )

        st.subheader("Traffic Classification")

        st.bar_chart(
            pd.DataFrame(
                {"Records": [normal, suspicious]},
                index=["Normal", "Suspicious"]
            )
        )

        st.subheader("File-wise Analysis")

        file_summary = (
            final_results.groupby(
                ["Source File", "Prediction"]
            ).size().unstack(fill_value=0)
        )

        st.dataframe(
            file_summary,
            use_container_width=True
        )

        st.subheader("Prediction Details")

        st.dataframe(
            final_results,
            use_container_width=True
        )

        csv = final_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Combined Prediction Report",
            data=csv,
            file_name="cybersentinel_combined_report.csv",
            mime="text/csv"
        )

    else:
        st.warning(
            "No valid CSV files were processed."
        )

else:
    st.info(
        "Upload one or multiple NSL-KDD CSV files to begin analysis."
    )

st.divider()

st.caption(
    "CyberSentinel AI | Educational ML-based intrusion detection. "
    "Predictions require independent security verification."
)
