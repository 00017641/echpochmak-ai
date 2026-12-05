"""Train any of the three models with your own hyperparameters and compare runs."""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app_utils import MODEL_NAMES, RANDOM_STATE, build_features, hero_names, load_csv, page_setup
from theme import footer, page_header, section

page_setup("Model Training")
page_header("Analyst · Models", "Model Training")
st.markdown("Train a model on the training set and score it on the **validation** set, exactly as in the "
            "notebook. Try different hyperparameters and compare your runs with the tuned models. "
            "(The test set is kept for the Evaluation page.)")

X_train, y_train, X_val, y_val, _, _ = build_features()
dense = [c for c in X_train.columns if not c.startswith("hero_")]

with st.sidebar:
    st.header("Settings")
    algo = st.selectbox("Algorithm", MODEL_NAMES)
    n_train = st.slider("Training matches", 10_000, len(X_train), min(50_000, len(X_train)), step=5_000)
    use_hero_cols = st.checkbox("Include the 127 hero one-hot columns", True)
    st.subheader("Hyperparameters")
    if algo == "Logistic Regression":
        C = st.select_slider("C (inverse regularisation)", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0], 3.0)
        scale = st.checkbox("Standardise engineered features", True)
        params = {"C": C, "scaled": scale}
    elif algo == "Random Forest":
        params = {"n_estimators": st.slider("Number of trees", 50, 400, 200, step=50),
                  "min_samples_leaf": st.select_slider("Min matches per leaf", [1, 5, 20, 50, 100, 200], 50),
                  "max_features": st.select_slider("Features per split", ["sqrt", 0.05, 0.1, 0.2, 0.4], 0.1),
                  "max_depth": st.select_slider("Max depth", [5, 10, 15, 30, None], None)}
    else:
        params = {"n_estimators": st.slider("Boosting rounds", 50, 1000, 200, step=50),
                  "learning_rate": st.select_slider("Learning rate", [0.005, 0.01, 0.03, 0.05, 0.1, 0.3], 0.01),
                  "num_leaves": st.select_slider("Leaves per tree", [3, 7, 15, 31, 63, 127], 7),
                  "min_child_samples": st.select_slider("Min matches per leaf", [5, 20, 50, 100, 200], 20),
                  "reg_lambda": st.select_slider("L2 regularisation", [0, 1, 5, 10, 50], 1),
                  "colsample_bytree": st.select_slider("Feature share per tree", [0.3, 0.5, 0.8, 1.0], 0.8)}
    train_clicked = st.button("Train model", type="primary", width="stretch")

features = list(X_train.columns) if use_hero_cols else dense


def make_model(algo, params):
    if algo == "Logistic Regression":
        steps = []
        if params["scaled"]:
            steps.append(("scale", ColumnTransformer([("s", StandardScaler(), [c for c in dense if c in features])],
                                                     remainder="passthrough")))
        steps.append(("model", LogisticRegression(C=params["C"], max_iter=3000)))
        return Pipeline(steps)
    if algo == "Random Forest":
        return RandomForestClassifier(**params, n_jobs=-1, random_state=RANDOM_STATE)
    return lgb.LGBMClassifier(**params, random_state=RANDOM_STATE, verbose=-1)


if "runs" not in st.session_state:
    st.session_state.runs = []

if train_clicked:
    idx = np.random.default_rng(RANDOM_STATE).choice(len(X_train), n_train, replace=False)
    model = make_model(algo, params)
    with st.spinner(f"Training {algo} on {n_train:,} matches..."):
        t0 = time.time()
        model.fit(X_train.iloc[idx][features], y_train[idx])
        secs = time.time() - t0
    p = model.predict_proba(X_val[features])[:, 1]
    run = {"run": len(st.session_state.runs) + 1, "model": algo, "train_matches": n_train,
           "hero_cols": use_hero_cols, "params": str(params), "seconds": round(secs, 1),
           "accuracy": accuracy_score(y_val, p >= 0.5), "roc_auc": roc_auc_score(y_val, p),
           "log_loss": log_loss(y_val, p), "brier": brier_score_loss(y_val, p)}
    st.session_state.runs.append(run)
    st.session_state.last = {"model": model, "proba": p, "algo": algo}

# ---------------- results of the last run
if "last" in st.session_state:
    last = st.session_state.runs[-1]
    ref = load_csv("metrics_validation.csv", index_col=0)
    tuned = ref.loc[f"{last['model']} (tuned)"]
    st.subheader(f"Run {last['run']}: {last['model']}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Validation accuracy", f"{last['accuracy']:.2%}", f"{last['accuracy'] - tuned['accuracy']:+.2%} vs tuned")
    c2.metric("ROC-AUC", f"{last['roc_auc']:.4f}", f"{last['roc_auc'] - tuned['roc_auc']:+.4f} vs tuned")
    c3.metric("Log-loss", f"{last['log_loss']:.4f}", f"{last['log_loss'] - tuned['log_loss']:+.4f}", delta_color="inverse")
    c4.metric("Brier", f"{last['brier']:.4f}", f"{last['brier'] - tuned['brier']:+.4f}", delta_color="inverse")
    c5.metric("Training time", f"{last['seconds']} s")

    left, right = st.columns(2)
    with left:
        fpr, tpr, _ = roc_curve(y_val, st.session_state.last["proba"])
        fig = px.area(x=fpr, y=tpr, title="ROC curve (validation)", labels={"x": "False positive rate", "y": "True positive rate"})
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
        st.plotly_chart(fig, width="stretch")
    with right:
        model = st.session_state.last["model"]
        names = hero_names()
        pretty = lambda c: names.get(int(c[5:]), c) + " (hero)" if c.startswith("hero_") else c
        if st.session_state.last["algo"] == "Logistic Regression":
            importance = pd.Series(model.named_steps["model"].coef_[0], index=features)
            label = "Coefficient (scaled features)"
        else:
            importance = pd.Series(model.feature_importances_, index=features)
            label = "Importance"
        top = importance.reindex(importance.abs().sort_values(ascending=False).index).head(15)
        top.index = [pretty(c) for c in top.index]
        fig = px.bar(top.iloc[::-1], orientation="h", title="15 most influential features",
                     labels={"value": label, "index": ""})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
else:
    st.info("Choose an algorithm and hyperparameters in the sidebar, then click **Train model**.")

# ---------------- run history
if st.session_state.runs:
    st.subheader("Your runs")
    runs = pd.DataFrame(st.session_state.runs)
    st.dataframe(runs.style.highlight_max(subset=["roc_auc", "accuracy"], props="background-color:#22320f;color:#9BE22D;font-weight:600")
                 .highlight_min(subset=["log_loss", "brier"], props="background-color:#22320f;color:#9BE22D;font-weight:600")
                 .format({"accuracy": "{:.2%}", "roc_auc": "{:.4f}", "log_loss": "{:.4f}", "brier": "{:.4f}"}),
                 hide_index=True, width="stretch")
    if st.button("Clear runs"):
        st.session_state.runs = []
        st.session_state.pop("last", None)
        st.rerun()

with st.expander("Hyperparameter search results from the notebook (3-fold CV on the training set)"):
    which = st.radio("Model", MODEL_NAMES, horizontal=True, key="cvmodel")
    cv = load_csv(f"cv_results_{which.lower().replace(' ', '_')}.csv")
    cols = [c for c in cv.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
    st.dataframe(cv[cols].sort_values("rank_test_score").round(4), hide_index=True, width="stretch")
footer()
