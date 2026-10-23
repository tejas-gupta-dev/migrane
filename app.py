import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

# =====================================================================
# Page setup (must be the first Streamlit call)
# =====================================================================
st.set_page_config(page_title="Migraine Type Predictor", page_icon="🧠", layout="wide")

# =====================================================================
# Constants
# =====================================================================
FEATURES = [
    "Age", "Duration", "Frequency", "Location", "Character", "Intensity",
    "Nausea", "Vomit", "Phonophobia", "Photophobia", "Visual", "Sensory",
    "Dysphasia", "Dysarthria", "Vertigo", "Tinnitus", "Hypoacusis",
    "Diplopia", "Defect", "Ataxia", "Conscience", "Paresthesia", "DPF",
]

LOCATION = {"None": 0, "Unilateral (one side)": 1, "Bilateral (both sides)": 2}
CHARACTER = {"None": 0, "Throbbing": 1, "Constant": 2}
INTENSITY = {"None": 0, "Mild": 1, "Medium": 2, "Severe": 3}

COMMON_SYMPTOMS = ["Nausea", "Vomit", "Phonophobia", "Photophobia", "Visual", "Sensory", "Vertigo", "Tinnitus"]
NEURO_SYMPTOMS = ["Dysphasia", "Dysarthria", "Hypoacusis", "Diplopia", "Defect", "Ataxia", "Conscience", "Paresthesia", "DPF"]
ALL_SYMPTOMS = [f for f in FEATURES if f not in ("Age", "Duration", "Frequency", "Location", "Character", "Intensity")]

# Edit the keys so they match the labels your model outputs (lowercase)
TYPE_INFO = {
    "typical aura with migraine": "Migraine with typical aura: headache preceded or accompanied by visual, sensory or speech disturbances.",
    "migraine without aura": "The most common type: moderate to severe throbbing pain, often with nausea and sensitivity to light and sound, but no aura.",
    "typical aura without migraine": "Aura symptoms (visual, sensory or speech) that occur without a headache following.",
    "familial hemiplegic migraine": "A rare inherited type with aura that includes temporary weakness on one side of the body.",
    "sporadic hemiplegic migraine": "Similar to familial hemiplegic migraine, but without a family history.",
    "basilar-type aura": "Aura with brainstem-related symptoms such as vertigo, double vision, ataxia or tinnitus.",
    "other": "A pattern that does not clearly fit the other categories.",
}

TIPS = [
    "Rest in a quiet, dark room during an episode.",
    "Stay hydrated and keep regular meal and sleep times.",
    "Keep a diary of episodes to spot personal triggers (stress, foods, sleep, screens).",
    "Limit caffeine and alcohol if they seem to trigger attacks.",
    "Discuss preventive and acute treatment options with a neurologist.",
]

RED_FLAGS = [
    "Sudden, severe 'worst headache of your life'",
    "Weakness, numbness or trouble speaking that does not go away",
    "Headache with fever, stiff neck or confusion",
    "Headache after a head injury",
    "Loss of consciousness or seizures",
]


# =====================================================================
# Loaders (cached)
# =====================================================================
@st.cache_resource
def load_artifacts():
    with open("migraine_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


@st.cache_data
def load_dataset(path="data.csv"):
    """Returns (X_dataframe, y_series) or (None, None) if the file is missing/unusable."""
    if not os.path.exists(path):
        return None, None
    df = pd.read_csv(path)
    target = "Type" if "Type" in df.columns else df.columns[-1]
    X = df.drop(columns=[target])
    if X.shape[1] != len(FEATURES):
        return None, None
    X.columns = FEATURES  # assume the same column order as the model's features
    return X, df[target]


model, scaler = load_artifacts()
X_data, y_data = load_dataset()

# =====================================================================
# Session state defaults
# =====================================================================
DEFAULTS = {
    "age": 25, "duration": 1, "frequency": 2,
    "location": "None", "character": "None", "intensity": "None",
    **{f"sym_{s}": "No" for s in ALL_SYMPTOMS},
    "result": None, "history": [],
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =====================================================================
# Sidebar: encoding switch + info
# =====================================================================
with st.sidebar:
    st.header("⚙️ Settings")
    enc = st.radio(
        "Yes/No encoding used in training data",
        ["Yes = 0, No = 1", "Yes = 1, No = 0"],
        help="If predictions look wrong (for example always 'Other'), switch this. "
             "Check data.csv: if symptoms such as Nausea are mostly 1 for common migraine, use 'Yes = 1'.",
    )
    YES_VALUE = 0 if enc.startswith("Yes = 0") else 1
    NO_VALUE = 1 - YES_VALUE

    st.divider()
    st.header("About")
    st.write("A machine learning model trained on migraine symptom data predicts the likely migraine type.")
    st.markdown("**How to use**\n1. Fill in the details\n2. Click **Predict**\n3. Check the Insights tab")
    st.warning("For educational purposes only. Not a medical diagnosis.")

    if st.button("🗑️ Clear history"):
        st.session_state.history = []
        st.session_state.result = None
        st.rerun()


# =====================================================================
# Helpers
# =====================================================================
def yes_no(label):
    choice = st.radio(label, ["Yes", "No"], horizontal=True, key=f"sym_{label}")
    return YES_VALUE if choice == "Yes" else NO_VALUE


def choice_box(label, options, key):
    name = st.selectbox(label, list(options.keys()), key=key)
    return options[name]


def code_to_name(options, code):
    for name, c in options.items():
        if c == code:
            return name
    return "None"


def clamp(v, lo, hi):
    return int(max(lo, min(hi, v)))


def load_row_into_form(idx):
    """Callback: copy a dataset row into the form widgets."""
    row = X_data.iloc[idx]
    st.session_state["age"] = clamp(row["Age"], 0, 100)
    st.session_state["duration"] = clamp(row["Duration"], 0, 3)
    st.session_state["frequency"] = clamp(row["Frequency"], 0, 10)
    st.session_state["location"] = code_to_name(LOCATION, int(row["Location"]))
    st.session_state["character"] = code_to_name(CHARACTER, int(row["Character"]))
    st.session_state["intensity"] = code_to_name(INTENSITY, int(row["Intensity"]))
    for s in ALL_SYMPTOMS:
        st.session_state[f"sym_{s}"] = "Yes" if int(row[s]) == YES_VALUE else "No"
    st.session_state["loaded_true_type"] = str(y_data.iloc[idx])


def build_report(res):
    conf = f"{res['confidence']:.1f}%" if res["confidence"] is not None else "n/a"
    lines = [
        "MIGRAINE TYPE PREDICTION REPORT",
        f"Generated: {res['time']}",
        "",
        f"Predicted type: {res['prediction']}",
        f"Confidence: {conf}",
        f"Symptoms reported: {res['symptom_count']} / {res['total_symptoms']}",
        "",
        "Inputs:",
    ]
    lines += [f"  {k}: {v}" for k, v in res["inputs"].items()]
    lines += ["", "This report is for educational purposes only and is not a medical diagnosis."]
    return "\n".join(lines)


# =====================================================================
# Header + tabs
# =====================================================================
st.title("🧠 Migraine Type Prediction")
st.caption("Enter the patient's details and symptoms to predict the migraine type.")

tab_predict, tab_insights, tab_data, tab_about = st.tabs(
    ["🔍 Predict", "💡 Insights", "🧪 Dataset Test", "ℹ️ About"]
)

# =====================================================================
# TAB 1: PREDICT
# =====================================================================
with tab_predict:
    with st.form("prediction_form"):
        st.subheader("📋 Basic Details")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (years)", min_value=0, max_value=100, key="age")
        with c2:
            duration = st.number_input("Duration of last episode (days)", min_value=0, max_value=3, key="duration")
        with c3:
            frequency = st.number_input("Episodes per month", min_value=0, max_value=10, key="frequency")

        st.subheader("🩺 Pain Characteristics")
        c1, c2, c3 = st.columns(3)
        with c1:
            location = choice_box("Location", LOCATION, "location")
        with c2:
            character = choice_box("Character", CHARACTER, "character")
        with c3:
            intensity = choice_box("Pain Intensity", INTENSITY, "intensity")

        st.subheader("🤢 Common Symptoms")
        cols = st.columns(4)
        values = {}
        for i, s in enumerate(COMMON_SYMPTOMS):
            with cols[i % 4]:
                values[s] = yes_no(s)

        st.subheader("⚠️ Neurological Symptoms")
        cols = st.columns(4)
        for i, s in enumerate(NEURO_SYMPTOMS):
            with cols[i % 4]:
                values[s] = yes_no(s)

        submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

    if submitted:
        row = [age, duration, frequency, location, character, intensity] + [values[s] for s in ALL_SYMPTOMS]
        features = np.array([row], dtype=float)

        with st.spinner("Analyzing symptoms..."):
            scaled = scaler.transform(features)
            pred = model.predict(scaled)[0]

            probs_df, confidence = None, None
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(scaled)[0]
                probs_df = (
                    pd.DataFrame({"Type": [str(c) for c in model.classes_], "Probability (%)": probs * 100})
                    .sort_values("Probability (%)", ascending=False)
                    .head(5)
                    .set_index("Type")
                )
                confidence = float(probs.max() * 100)

        symptom_count = sum(1 for s in ALL_SYMPTOMS if values[s] == YES_VALUE)

        st.session_state.result = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "prediction": str(pred),
            "confidence": confidence,
            "probs": probs_df,
            "symptom_count": symptom_count,
            "total_symptoms": len(ALL_SYMPTOMS),
            "raw": features.tolist(),
            "scaled": np.round(scaled, 2).tolist(),
            "inputs": {
                "Age": age, "Duration (days)": duration, "Episodes/month": frequency,
                "Location": code_to_name(LOCATION, location),
                "Character": code_to_name(CHARACTER, character),
                "Intensity": code_to_name(INTENSITY, intensity),
                **{s: ("Yes" if values[s] == YES_VALUE else "No") for s in ALL_SYMPTOMS},
            },
        }
        st.session_state.history.append({
            "Time": st.session_state.result["time"],
            "Age": age,
            "Predicted type": str(pred),
            "Confidence (%)": round(confidence, 1) if confidence is not None else None,
        })

    res = st.session_state.result
    if res:
        st.divider()
        st.success("Prediction complete")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Migraine Type", res["prediction"])
        m2.metric("Confidence", f"{res['confidence']:.1f}%" if res["confidence"] is not None else "n/a")
        m3.metric("Symptoms reported", f"{res['symptom_count']} / {res['total_symptoms']}")

        if st.session_state.get("loaded_true_type"):
            true_type = st.session_state["loaded_true_type"]
            if true_type == res["prediction"]:
                st.info(f"Matches the dataset row you loaded (true type: {true_type}).")
            else:
                st.warning(f"The dataset row you loaded has true type: {true_type}. "
                           f"If this keeps differing, check the Yes/No encoding in the sidebar.")

        st.download_button(
            "📄 Download report",
            data=build_report(res),
            file_name="migraine_report.txt",
            mime="text/plain",
        )

        with st.expander("🔧 Debug: what the model received"):
            st.write("Model classes:", [str(c) for c in model.classes_])
            st.write("Feature order:", FEATURES)
            st.write("Raw features:", res["raw"])
            st.write("Scaled features:", res["scaled"])

        st.info("See the **Insights** tab for details, tips and warning signs.")

# =====================================================================
# TAB 2: INSIGHTS
# =====================================================================
with tab_insights:
    res = st.session_state.result
    if not res:
        st.info("Make a prediction first to see insights here.")
    else:
        st.subheader(f"About: {res['prediction']}")
        st.write(TYPE_INFO.get(res["prediction"].strip().lower(), "No description available for this type."))

        if res["probs"] is not None:
            st.subheader("📊 Model confidence by type")
            st.bar_chart(res["probs"])

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("🌿 Self-care tips")
            for t in TIPS:
                st.markdown(f"- {t}")
        with c2:
            st.subheader("🚨 Seek urgent care if")
            for r in RED_FLAGS:
                st.markdown(f"- {r}")

    if st.session_state.history:
        st.subheader("🕒 Prediction history (this session)")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)

# =====================================================================
# TAB 3: DATASET TEST
# =====================================================================
with tab_data:
    st.subheader("🧪 Test the model on your dataset")
    if X_data is None:
        st.info("data.csv was not found next to app.py (or its column count is not 23 + Type). "
                "Put data.csv in the same folder to enable this tab.")
    else:
        try:
            all_pred = model.predict(scaler.transform(X_data.values.astype(float)))
            acc = float((all_pred == y_data.values).mean())
            c1, c2 = st.columns(2)
            c1.metric("Accuracy on data.csv", f"{acc * 100:.1f}%")
            c2.metric("Rows", len(X_data))

            dist = pd.DataFrame({
                "Actual": y_data.astype(str).value_counts(),
                "Predicted": pd.Series(all_pred).astype(str).value_counts(),
            }).fillna(0).astype(int)
            st.write("**Class distribution: actual vs predicted**")
            st.dataframe(dist, use_container_width=True)
            if acc < 0.6:
                st.warning("Low accuracy on the training data itself. The saved model may not match this dataset; "
                           "consider retraining (for example on balanced_migraine_data.csv) and saving new .pkl files.")
        except Exception as e:
            st.error(f"Could not run the model on data.csv: {e}")

        st.divider()
        st.write("**Load a real row into the form**")
        st.caption("Picks a row, fills the Predict form, and remembers its true type so you can compare.")
        types = sorted(y_data.astype(str).unique())
        pick = st.selectbox("Migraine type", types)
        idxs = np.where(y_data.astype(str).values == pick)[0]
        if len(idxs):
            n = st.slider("Row number within this type", 1, len(idxs), 1)
            st.button(
                "⬇️ Load this row into the form",
                on_click=load_row_into_form,
                args=(int(idxs[n - 1]),),
            )
            st.dataframe(X_data.iloc[[int(idxs[n - 1])]], use_container_width=True, hide_index=True)
            st.caption("After clicking, go to the Predict tab and press Predict. "
                       "Note: symptom columns with values above 1 are shown as Yes only if equal to the chosen Yes value.")

# =====================================================================
# TAB 4: ABOUT
# =====================================================================
with tab_about:
    st.subheader("About this project")
    st.write(
        "This project applies machine learning to classify migraine types from symptoms and to study "
        "which features matter most. Models explored include Logistic Regression, Decision Trees, "
        "Random Forests, SVM, Gradient Boosting, KNN and a Deep Neural Network."
    )
    st.markdown("**Input encoding:** choose the Yes/No convention in the sidebar to match your training data.")
    st.warning("This tool does not replace professional medical advice, diagnosis or treatment.")

# import streamlit as st
# import pickle
# import numpy as np


# # Load the trained model
# with open('migraine_model.pkl', 'rb') as f:
#     model = pickle.load(f)

# with open('scaler.pkl', 'rb') as f1:
#     scaler = pickle.load(f1)


# # Title of the app
# st.title("Migraine Type Prediction")

# # Create form for user input
# with st.form("prediction_form"):
#     st.header("Enter the following features:")
    
#     age = st.number_input("Age (years)", min_value=0, max_value=100, value=25)
#     duration = st.number_input("Duration of symptoms in last episode (days)", min_value=0, max_value=3, value=0)
#     frequency = st.number_input("Frequency of episodes per month", min_value=0, max_value=10, value=0)
#     location = st.number_input("Location 0 : None, 1 : Unilateral, 2 : Bilateral", min_value=0, max_value=2, value=0)
#     character = st.number_input("Character 0 : None, 1 : Throbbing, 2 : Constant", min_value=0, max_value=2, value=0)
#     intensity = st.number_input("Pain Intensity 0 : None, 1 : Mild, 2 : Medium, 3 : Severe", min_value=0, max_value=3, value=0)
#     nausea = st.number_input("Nausea 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     vomit = st.number_input("Vomit 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     phonophobia = st.number_input("Phonophobia 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     photophobia = st.number_input("Photophobia 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     visual = st.number_input("Visual 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     sensory = st.number_input("Sensory 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     dysphasia = st.number_input("Dysphasia 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     dysarthria = st.number_input("Dysarthria 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     vertigo = st.number_input("Vertigo 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     tinnitus = st.number_input("Tinnitus 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     hypoacusis = st.number_input("Hypoacusis 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     diplopia = st.number_input("Diplopia 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     defect = st.number_input("Defect 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     ataxia = st.number_input("Ataxia 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     conscience = st.number_input("Conscience 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     paresthesia = st.number_input("Paresthesia 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
#     dpf = st.number_input("DPF 0 : Yes, 1 : No", min_value=0, max_value=1, value=0)
   
    
 
#     submitted = st.form_submit_button("Predict")
    
#     if submitted:
#         features = np.array([[age, duration, frequency, location, character, intensity, nausea, vomit, 
#                               phonophobia, photophobia, visual, sensory, dysphasia, dysarthria, vertigo, 
#                               tinnitus, hypoacusis, diplopia, defect, ataxia, conscience, paresthesia, dpf]])
        
#         features = scaler.transform(features)

#         prediction = model.predict(features)
#         st.subheader(f"The predicted type of migraine is: {prediction[0]}")

