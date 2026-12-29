"""Streamlit app: loads the saved model and predicts a diamond's price. No training here.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from inference import forward, load_weights
from preprocess import ORDINAL, encode, scale, to_dollars

ROOT = Path(__file__).parent
NUMBERS = ["carat", "depth", "table", "x", "y", "z"]
DEFAULTS = {"carat": 0.70, "cut": "Ideal", "color": "G", "clarity": "VS2",
            "depth": 61.8, "table": 57.0, "x": 5.70, "y": 5.73, "z": 3.53}

st.set_page_config(page_title="Diamond Price Estimator", page_icon="💎")


def find(folder, name):
    """Use the file inside its folder, or at the top level if it was uploaded without folders."""
    path = ROOT / folder / name
    return path if path.exists() else ROOT / name


@st.cache_resource
def load():
    """Load the saved files once and reuse them."""
    model = load_weights(find("model", "diamond_model.keras"))
    stats = json.loads((find("model", "preprocessing.json")).read_text())
    report = json.loads((find("outputs", "results.json")).read_text())
    examples = pd.read_csv(find("outputs", "demo_examples.csv"))
    return model, stats, report["test_results"]["Neural network"], examples


model, stats, test, examples = load()

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def use_example():
    """Copy the chosen test-set diamond into the input fields."""
    i = st.session_state.example
    if i is not None:
        for key in DEFAULTS:
            value = examples.at[i, key]
            st.session_state[key] = float(value) if key in NUMBERS else value


st.title("💎 Diamond Price Estimator")
st.write("Describe a round-cut diamond to estimate its price.")

st.selectbox(
    "Load a real diamond from the test set (optional)",
    options=list(examples.index), index=None, key="example", on_change=use_example,
    format_func=lambda i: f"{examples.at[i, 'carat']} carat, {examples.at[i, 'cut']}, "
                          f"actual price ${examples.at[i, 'price']:,.0f}",
)

left, right = st.columns(2)
with left:
    st.number_input("Carat (weight)", min_value=0.0, step=0.01, key="carat")
    st.selectbox("Cut (worst to best)", ORDINAL["cut"], key="cut")
    st.selectbox("Color (J worst, D best)", ORDINAL["color"], key="color")
    st.selectbox("Clarity (worst to best)", ORDINAL["clarity"], key="clarity")
with right:
    st.number_input("Length x (mm)", min_value=0.0, step=0.01, key="x")
    st.number_input("Width y (mm)", min_value=0.0, step=0.01, key="y")
    st.number_input("Height z (mm)", min_value=0.0, step=0.01, key="z")
    st.number_input("Depth (%)", min_value=0.0, step=0.1, key="depth")
    st.number_input("Table (%)", min_value=0.0, step=0.5, key="table")

if st.button("Estimate price", type="primary"):
    row = {key: st.session_state[key] for key in DEFAULTS}
    if any(row[k] is None or row[k] <= 0 for k in NUMBERS):
        st.error("All measurements must be greater than zero.")
    else:
        matrix = scale(encode(pd.DataFrame([row])), stats)
        price = to_dollars(forward(model, matrix).ravel(), stats)[0]
        st.metric("Estimated price (USD)", f"${price:,.0f}")

        notes = []
        for name in NUMBERS:
            low, high = stats["ranges"][name]
            if not low <= row[name] <= high:
                notes.append(f"{name} is outside the training range ({low:g} to {high:g}).")
        implied = 200 * row["z"] / (row["x"] + row["y"])
        if abs(implied - row["depth"]) > 2:
            notes.append(f"Depth does not match x, y, z (they imply about {implied:.1f}%).")
        if notes:
            st.warning("Treat this estimate with caution:\n\n" + "\n".join(f"- {n}" for n in notes))

st.caption(
    f"Test-set performance: MAE \\${test['MAE']:,.0f}, RMSE \\${test['RMSE']:,.0f}, "
    f"R² {test['R2']:.3f}. Prices come from a historical dataset, "
    "so this is a course demonstration and not a current market valuation."
)
