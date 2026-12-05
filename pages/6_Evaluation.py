"""Final test-set evaluation of the three tuned models and the baselines."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from app_utils import BRACKETS, MODEL_NAMES, load_csv, page_setup
from theme import footer, page_header, section

page_setup("Evaluation")
_n_test = len(load_csv("test_predictions.csv"))
page_header("Analyst · Results", "Evaluation",
            f"All numbers on this page come from the {_n_test:,} test matches, which were never used for feature statistics, tuning or model choice.")

metrics = load_csv("metrics_test.csv", index_col=0)
preds = load_csv("test_predictions.csv")
y = preds["y_true"].to_numpy()
models = [c for c in preds.columns if c not in ("y_true", "rank_bracket")]

# ---------------- metrics table
st.subheader("Model comparison")
show = metrics[["accuracy", "roc_auc", "auc_95ci", "log_loss", "brier", "precision", "recall", "f1", "fit_time_s"]]
st.dataframe(show.style.format({c: "{:.4f}" for c in ["accuracy", "roc_auc", "log_loss", "brier", "precision", "recall", "f1"]}
                               | {"fit_time_s": "{:.1f}"}, na_rep="-")
             .highlight_max(subset=["accuracy", "roc_auc"], props="background-color:#22320f;color:#9BE22D;font-weight:600")
             .highlight_min(subset=["log_loss", "brier"], props="background-color:#22320f;color:#9BE22D;font-weight:600"),
             width="stretch")
with st.expander("What each metric means and why it was chosen"):
    st.markdown("""
- **Accuracy**: share of matches with the correct winner. Fair here because the classes are balanced (50.7 % Radiant).
- **ROC-AUC** (*main metric*): how well the model ranks winning drafts above losing ones; 0.5 = random. The Draft
  Assistant ranks heroes, so ranking quality matters most. The 95 % interval comes from 300 bootstrap resamples.
- **Log-loss / Brier score**: quality of the probabilities (lower is better). The app shows win chances to users,
  so they must be honest.
- **Precision / Recall / F1**: for the "Radiant wins" class, for a complete classification report.""")

metric = st.radio("Compare models on", ["roc_auc", "accuracy", "log_loss", "brier", "f1"], horizontal=True)
bar_colors = {m: ("#9BE22D" if m == "Logistic Regression" else "#3b4555" if m.startswith("Baseline") else "#2F7BFF")
              for m in metrics.index}
fig = px.bar(metrics.reset_index(), x=metric, y="index", orientation="h", color="index",
             color_discrete_map=bar_colors, title=f"Test {metric}  (final model in lime)", labels={"index": ""})
fig.update_layout(showlegend=False)
if metric in ("roc_auc", "accuracy"):
    fig.update_xaxes(range=[0.48, metrics[metric].max() + 0.02])
st.plotly_chart(fig, width="stretch")

# ---------------- ROC + calibration
left, right = st.columns(2)
picked = st.multiselect("Models in the charts", models, default=[m for m in models if not m.startswith("Baseline: maj")])
with left:
    fig = go.Figure()
    for m in picked:
        fpr, tpr, _ = roc_curve(y, preds[m])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{m} ({roc_auc_score(y, preds[m]):.3f})", mode="lines"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash="dash", color="gray")))
    fig.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate",
                      legend=dict(x=0.45, y=0.05))
    st.plotly_chart(fig, width="stretch")
with right:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.2, 0.8], y=[0.2, 0.8], name="Perfect", line=dict(dash="dash", color="gray")))
    for m in picked:
        if preds[m].nunique() < 3:
            continue
        frac, mean = calibration_curve(y, preds[m], n_bins=10, strategy="quantile")
        fig.add_trace(go.Scatter(x=mean, y=frac, name=m, mode="lines+markers"))
    fig.update_layout(title="Calibration: predicted vs actual win rate",
                      xaxis_title="Predicted probability Radiant wins", yaxis_title="Actual Radiant win rate")
    st.plotly_chart(fig, width="stretch")

# ---------------- confusion matrix with adjustable threshold
st.subheader("Confusion matrix")
c1, c2 = st.columns([1, 2])
with c1:
    model = st.selectbox("Model", MODEL_NAMES)
    threshold = st.slider("Decision threshold (predict Radiant if probability ≥)", 0.30, 0.70, 0.50, 0.01)
    pred = (preds[model] >= threshold).astype(int)
    st.metric("Accuracy at this threshold", f"{(pred == y).mean():.2%}")
    st.metric("Share predicted Radiant", f"{pred.mean():.1%}")
    st.caption("Moving the threshold trades Radiant recall against Dire recall. 0.5 is used because both "
               "mistakes cost the same in this application.")
with c2:
    cm = confusion_matrix(y, pred)
    fig = px.imshow(cm, text_auto=True, x=["Dire win", "Radiant win"], y=["Dire win", "Radiant win"],
                    labels={"x": "Predicted", "y": "Actual", "color": "Matches"}, color_continuous_scale="Blues",
                    title=f"{model} at threshold {threshold:.2f}")
    st.plotly_chart(fig, width="stretch")

# ---------------- by rank
st.subheader("Performance by rank bracket")
rows = []
for b, g in preds.groupby("rank_bracket"):
    for m in MODEL_NAMES:
        rows.append({"bracket": BRACKETS[b], "model": m, "matches": len(g),
                     "roc_auc": roc_auc_score(g["y_true"], g[m]), "accuracy": ((g[m] >= 0.5) == g["y_true"]).mean()})
by = pd.DataFrame(rows)
fig = px.line(by, x="bracket", y="roc_auc", color="model", markers=True,
              category_orders={"bracket": list(BRACKETS.values())}, title="Test ROC-AUC per rank bracket")
st.plotly_chart(fig, width="stretch")
st.caption("The draft predicts best at lower ranks and worst in Ancient/Divine: skilled players can play "
           "around a weaker draft.")

# ---------------- recommendation check
st.subheader("Do the recommendations work?")
rc = load_csv("recommendation_check.csv")
st.markdown("For 1,500 test matches we hid one Radiant hero and asked Echpochmak AI to rank all available "
            "heroes. Teams whose real pick was **high in our ranking** won more often:")
fig = px.bar(rc, x="recommendation", y="actual_win_rate", text_auto=".1%", range_y=[0.35, 0.65],
             labels={"recommendation": "Where the real pick ranked in our list", "actual_win_rate": "Actual win rate"})
fig.add_hline(y=0.5, line_dash="dash", line_color="red")
st.plotly_chart(fig, width="stretch")

st.success("**Final model: Logistic Regression (C = 3).** Highest test ROC-AUC and the best log-loss and Brier "
           "score, smooth well-calibrated probabilities, interpretable coefficients, and fast enough to score "
           "every hero instantly. Random Forest is statistically tied on AUC but slower and less interpretable.")
footer()
