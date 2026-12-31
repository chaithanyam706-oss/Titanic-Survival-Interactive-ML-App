import os
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")

st.set_page_config(page_title="Titanic Survival Lab", page_icon="🚢", layout="centered")

st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#f4f8ff 0%,#eef8f7 100%);}
.main .block-container {max-width:860px;padding-top:2rem;padding-bottom:3rem;}
.hero {padding:1.7rem 1.8rem;border-radius:24px;background:linear-gradient(120deg,#102b46,#2364aa 58%,#2a9d8f);color:white;margin-bottom:1.2rem;box-shadow:0 12px 30px rgba(16,43,70,.16);}
.hero h1 {color:white;margin:0;font-size:2.2rem;}
.hero p {color:#e7f1ff;margin:.45rem 0 0;font-size:1rem;}
.card {background:white;border:1px solid #dce8f2;padding:1rem 1.2rem;border-radius:17px;margin:.7rem 0;box-shadow:0 5px 18px rgba(24,60,90,.05);}
div.stButton>button {background:linear-gradient(90deg,#2364aa,#2a9d8f);color:white;border:0;border-radius:13px;padding:.72rem 1.2rem;font-weight:700;width:100%;}
div.stButton>button:hover {color:white;border:1px solid #2364aa;}
[data-testid="stMetric"] {background:white;border:1px solid #dce8f2;padding:1rem;border-radius:16px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🚢 Titanic Survival Lab</h1>
  <p>Explore a historical machine-learning example with an interactive passenger profile.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("### 🎛️ Build a passenger profile")
st.write("Choose the details below and ask the model for an estimated survival probability.")

left, right = st.columns(2)
with left:
    pclass = st.selectbox("🎟️ Ticket class", [1, 2, 3], index=2,
                          help="1 = first class, 2 = second class, 3 = third class")
    sex_label = st.radio("Passenger sex", ["Female", "Male"], horizontal=True)
with right:
    age = st.slider("🎂 Age", 1, 80, 30)
    fare = st.slider("💷 Fare paid", 0.0, 500.0, 30.0, 1.0)

sex = 1 if sex_label == "Female" else 0
input_row = pd.DataFrame([[pclass, sex, age, fare]], columns=FEATURES)

st.markdown(
    '<div class="card">📌 <b>Model inputs</b><br>'
    'Ticket class, encoded sex, age and fare — kept in the same feature order as training.</div>',
    unsafe_allow_html=True
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if st.button("✨ Predict survival probability"):
    try:
        if not os.path.exists(MODEL_PATH):
            st.error("The model file is missing. Add model.joblib to this project folder.")
            st.stop()
        loaded_model = load_model()
        probabilities = loaded_model.predict_proba(input_row)[0]
        chance = float(probabilities[list(loaded_model.classes_).index(1)])
        st.markdown("### 📊 Prediction result")
        st.metric("Estimated chance of survival", f"{chance:.0%}")
        st.progress(max(0.0, min(1.0, chance)))
        if chance >= 0.5:
            st.success("The model leans toward **survived** for this passenger profile.")
        else:
            st.warning("The model leans toward **did not survive** for this passenger profile.")
        st.caption("This is a probability estimate, not a certainty.")
    except FileNotFoundError:
        st.error("The model file could not be found. Please add model.joblib and try again.")
    except (ValueError, KeyError, AttributeError):
        st.error("The app could not process these inputs. Please check the values and try again.")
    except Exception:
        st.error("Something went wrong while loading the model or predicting. Please check the project files.")

st.divider()
st.markdown("### ℹ️ About this project")
st.markdown("""
<div class="card">
This educational app demonstrates a Decision Tree classifier using passenger class, sex, age and fare.
The bundled model is a temporary demonstration model trained on generated practice data because the
Titanic dataset could not be downloaded in this environment. Replace it with the model trained from
Project 04 before final submission. This app is not advice or a reliable prediction about any real person.
</div>
""", unsafe_allow_html=True)

st.caption("PROJECT 05  •  DATA SCIENCE & AI  •  STREAMLIT INTERACTIVE APP")
