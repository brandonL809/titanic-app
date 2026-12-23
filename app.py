"""Titanic Survival App. Run: streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Titanic Survival App", page_icon="🚢",
                   layout="wide")
st.title("Titanic Survival App 🚢")
st.write("Explore the Titanic passenger data, then predict whether a "
         "passenger **survived**.")
st.markdown("Data: *Titanic - Machine Learning from Disaster* (Kaggle)")

HERE = Path(__file__).parent

# ---- 1. Data + EDA ----------------------------------------------------


@st.cache_data
def load_data():
    return pd.read_csv(HERE / "data" / "train.csv")


df = load_data()
st.dataframe(df, hide_index=True, height=250)

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", len(df))
col2.metric("Survival rate", f"{df['Survived'].mean():.1%}")
col3.metric("Missing values", int(df.isna().sum().sum()))

tab_bar, tab_hist, tab_predict = st.tabs(
    ["Survival by sex", "Age distribution", "Predict survival"])


def explain(why, what, so_what):
    st.info(f"**WHY this chart?** {why}\n\n"
            f"**WHAT it shows:** {what}\n\n"
            f"**SO WHAT?** {so_what}")


labelled = df.assign(Outcome=df["Survived"].map({0: "Did not survive",
                                                 1: "Survived"}))

with tab_bar:
    counts = labelled.groupby(["Sex", "Outcome"]).size().reset_index(name="count")
    st.plotly_chart(px.bar(counts, x="Sex", y="count", color="Outcome",
                           barmode="group", text="count"))
    rate = df.groupby("Sex")["Survived"].mean()
    explain(why="Bars compare the number of survivors between groups.",
            what=f"{rate['female']:.0%} of women survived, "
                 f"but only {rate['male']:.0%} of men.",
            so_what="Sex is a strong feature for predicting survival.")

with tab_hist:
    st.plotly_chart(px.histogram(labelled, x="Age", color="Outcome",
                                 nbins=30, barmode="overlay"))
    child_rate = df.loc[df["Age"] < 10, "Survived"].mean()
    explain(why="A histogram shows how ages are spread for each outcome.",
            what=f"Median age is {df['Age'].median():.0f} years; "
                 f"{child_rate:.0%} of children under 10 survived. "
                 f"Age is missing for {df['Age'].isna().sum()} passengers.",
            so_what="Keep Age as a feature and fill the missing values "
                    "with the median.")

# ---- 3. Predict -------------------------------------------------------

MODEL_PATH = HERE / "models" / "titanic.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def prepare(values, model):
    """Same steps as train_model.py: get_dummies, same columns."""
    X = pd.get_dummies(pd.DataFrame([values]), dtype=int)
    return X.reindex(columns=model.feature_names_in_, fill_value=0)


with tab_predict:
    if not MODEL_PATH.exists():
        st.error("No model file. Run train_model.py first.")
        st.stop()
    model = load_model()

    ports = {"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"}
    with st.form("survival_form"):
        left, right = st.columns(2)
        pclass = left.selectbox("Passenger class (1 = first)", [1, 2, 3],
                                index=None)
        sex = right.selectbox("Sex", ["female", "male"], index=None)
        age = left.number_input("Age (years)", min_value=0.0, max_value=100.0,
                                value=None)
        fare = right.number_input("Ticket fare (£)", min_value=0.0, value=None)
        sibsp = left.number_input("Siblings / spouses aboard (people)",
                                  min_value=0, step=1, value=None)
        parch = right.number_input("Parents / children aboard (people)",
                                   min_value=0, step=1, value=None)
        port = left.selectbox("Port of embarkation", list(ports),
                              format_func=ports.get, index=None)
        submitted = st.form_submit_button("Predict")

    values = {"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
              "Parch": parch, "Fare": fare, "Embarked": port}

    if submitted and None in values.values():
        st.error("Please fill in every field.")
    elif submitted:
        X_new = prepare(values, model)
        outcome = "Survived" if model.predict(X_new)[0] == 1 else "Did not survive"
        chance = model.predict_proba(X_new)[0][1]
        st.success(f"**{outcome}**")
        st.write(f"The model estimates a {chance:.0%} chance of survival for a "
                 "passenger like this. It is an estimate from historical data, "
                 "not a certainty.")
