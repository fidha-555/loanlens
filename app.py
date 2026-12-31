import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import clean

st.set_page_config(page_title="LoanLens", page_icon="🔍")
ROOT = Path(__file__).parent
REPORTS = ROOT / "reports"
if not (ROOT / "loan_pipeline.joblib").exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()
model = st.cache_resource(joblib.load)(ROOT / "loan_pipeline.joblib")

DEFAULTS = dict(no_of_dependents=2, education="Graduate", self_employed="No",
                income_annum=5_000_000, loan_amount=15_000_000, loan_term=10, cibil_score=650,
                residential_assets_value=5_000_000, commercial_assets_value=3_000_000,
                luxury_assets_value=10_000_000, bank_asset_value=3_000_000)
state = st.session_state
state.setdefault("page", "home")
state.setdefault("data", dict(DEFAULTS))
data = state.data

st.markdown("""<style>
.block-container {max-width: 820px; padding-top: 3.5rem}
.brand {font-size: 1.4rem; font-weight: 800; color: #e6edf7}
.hero {text-align: center; padding: 1.5rem 0}
.hero h1 {font-size: 3rem}
[class*="st-key-card"] {background: #161b26; border-top: 5px solid #3b82f6; border-radius: 16px; padding: 1.2rem}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="brand">🔍 LoanLens</div>', unsafe_allow_html=True)


def go(page):
    state.page = page


def fill(cibil):
    state.data = dict(DEFAULTS, cibil_score=cibil)
    state.note = f"Example filled: CIBIL score {cibil}. Click Next, then Predict."


def save(key):
    state.data[key] = state[key]


def number(label, key, low, high, step=1):
    state[key] = state.data[key]
    st.number_input(label, low, high, step=step, key=key, on_change=save, args=(key,))


def choice(label, key, options):
    state[key] = state.data[key]
    st.selectbox(label, options, key=key, on_change=save, args=(key,))


if state.page == "home":
    with st.container(border=True, key="card_home"):
        st.markdown('<div class="hero"><h1>LoanLens</h1><p>Enter applicant details and get a '
                    'preliminary loan approval prediction using Machine Learning.</p></div>',
                    unsafe_allow_html=True)
        st.columns([1, 2, 1])[1].button("Check Loan Eligibility →", type="primary",
                                        width="stretch", on_click=go, args=("applicant",))
        for col, (title, text) in zip(st.columns(3), [
                ("🤖 Machine learning", "Decision tree chosen from four models."),
                ("⚡ Instant prediction", "Result and probability in one click."),
                ("📊 Data driven", "Uses income, CIBIL score, loan and assets.")]):
            with col.container(border=True, height=170):
                st.markdown(f"**{title}**")
                st.caption(text)
    with st.expander("Model comparison and evaluation"):
        summary = json.loads((REPORTS / "summary.json").read_text())
        st.write(f"Selected model: **{summary['best_model']}**")
        st.dataframe(pd.read_csv(REPORTS / "model_comparison.csv"), hide_index=True)
        st.image(str(REPORTS / "cm_decision.png"))
        st.image(str(REPORTS / "feature_importance.png"))

elif state.page == "applicant":
    st.button("← Back to Home", on_click=go, args=("home",))
    st.header("Applicant Information")
    left, right = st.columns(2)
    left.button("⚡ Approved sample", width="stretch", on_click=fill, args=(750,))
    right.button("⚠️ High-risk sample", width="stretch", on_click=fill, args=(400,))
    if "note" in state:
        st.success(state.pop("note"))
    data = state.data
    with st.container(border=True, key="card_applicant"):
        left, right = st.columns(2)
        with left:
            number("Dependents", "no_of_dependents", 0, 10)
            choice("Self employed", "self_employed", ["No", "Yes"])
        with right:
            choice("Education", "education", ["Graduate", "Not Graduate"])
    st.button("Next: Financial details →", type="primary", on_click=go, args=("financial",))

elif state.page == "financial":
    st.button("← Back", on_click=go, args=("applicant",))
    st.header("Financial and Loan Information")
    with st.container(border=True, key="card_loan"):
        left, right = st.columns(2)
        with left:
            number("Annual income (₹)", "income_annum", 0, 100_000_000, 100_000)
            number("Loan amount (₹)", "loan_amount", 0, 500_000_000, 100_000)
            number("Loan term (years)", "loan_term", 1, 30)
            number("CIBIL score", "cibil_score", 300, 900)
        with right:
            for key, label in [("residential_assets_value", "Residential"),
                               ("commercial_assets_value", "Commercial"),
                               ("luxury_assets_value", "Luxury"), ("bank_asset_value", "Bank")]:
                number(f"{label} assets (₹)", key, 0, 500_000_000, 100_000)
    valid = data["income_annum"] > 0 and data["loan_amount"] > 0
    if not valid:
        st.error("Annual income and loan amount must be greater than zero.")
    st.button("Predict", type="primary", disabled=not valid, on_click=go, args=("result",))

else:
    row = clean(pd.DataFrame([data]))
    approved = model.predict(row)[0] == 1
    word, color = ("LOAN APPROVED", "#34d399") if approved else ("LOAN REJECTED", "#f87171")
    with st.container(border=True, key="card_result"):
        st.markdown(f'<div class="hero"><h1 style="color:{color}">{"✅" if approved else "❌"}<br>{word}</h1>'
                    '<p>Based on the details given, this is the model’s prediction.</p></div>',
                    unsafe_allow_html=True)
        if hasattr(model, "predict_proba"):
            p = float(model.predict_proba(row)[0, 1])
            st.progress(p, text=f"Model approval probability: {p:.1%}")
        if not (200_000 <= data["income_annum"] <= 9_900_000
                and 300_000 <= data["loan_amount"] <= 39_500_000 and 2 <= data["loan_term"] <= 20):
            st.warning("Some values are outside the training range, so this is less reliable.")
        st.info("Academic ML prediction, not a real financial decision. Probabilities are not calibrated.")
        st.button("↻ Check another application", type="primary", on_click=go, args=("applicant",))
