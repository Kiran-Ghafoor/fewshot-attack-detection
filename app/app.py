import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent.parent
KNOWN = ["BENIGN", "DoS Hulk", "PortScan", "FTP-Patator", "SSH-Patator"]
UNKNOWN_LABEL = "Unknown / Needs Review"

st.set_page_config(page_title="Few-Shot Unknown Attack Detection", layout="wide")


@st.cache_resource
def load_model():
    feats = json.load(open(BASE / "models" / "features.json"))
    arrays = np.load(BASE / "models" / "model.npz")
    return feats, {k: arrays[k] for k in arrays.files}


def embed(M, X):
    h = np.maximum(X @ M["W0"].T + M["b0"], 0)
    h = np.maximum(h @ M["W1"].T + M["b1"], 0)
    return h @ M["W2"].T + M["b2"]


def nearest(M, X):
    Z = embed(M, X)
    d = np.sqrt(((Z[:, None, :] - M["protos"][None, :, :]) ** 2).sum(-1))
    return d.min(1), d.argmin(1)


def predict(raw, feats, M):
    missing = [c for c in feats if c not in raw.columns]
    if missing:
        return None, "Missing required columns: " + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
    X = raw[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(X) == 0:
        return None, "No valid rows left after removing missing or infinite values."
    Xc = np.clip(X.values.astype("float32"), M["lo"], M["hi"])
    Xs = ((Xc - M["mean"]) / M["scale"]).astype("float32")
    dist, idx = nearest(M, Xs)
    tau = float(M["tau"])
    names = np.array(KNOWN)[idx]
    decision = np.where(dist > tau, UNKNOWN_LABEL, names)
    return pd.DataFrame({"Nearest known class": names, "Distance": dist.round(3),
                         "Threshold": round(tau, 3), "Decision": decision}, index=X.index), None


feats, M = load_model()

st.title("Few-Shot Unknown Attack Detection")
st.warning("Offline academic demo (Track A research prototype). Not a live intrusion prevention system. "
           "Model outputs can be wrong and must not be used for real security decisions.")

tab1, tab2, tab3, tab4 = st.tabs(["Try the model", "Threshold explorer", "Experiments", "Model summary"])

with tab1:
    source = st.radio("Input", ["Use the sample flows (60 flows)", "Upload my own CSV"], horizontal=True)
    raw = None
    if source.startswith("Use"):
        raw = pd.read_csv(BASE / "data" / "sample" / "demo_flows.csv")
    else:
        up = st.file_uploader("CIC-IDS2017 style flow CSV (needs the 77 feature columns)", type="csv")
        if up is not None:
            try:
                raw = pd.read_csv(up, low_memory=False)
            except Exception:
                st.error("This file could not be read as a CSV.")
    if raw is not None:
        raw.columns = raw.columns.str.strip()
        if len(raw) > 20000:
            raw = raw.sample(20000, random_state=0)
            st.info("Large file: 20,000 random rows were used.")
        result, err = predict(raw, feats, M)
        if err:
            st.error(err)
        else:
            n_unk = int((result["Decision"] == UNKNOWN_LABEL).sum())
            a, b, c = st.columns(3)
            a.metric("Flows checked", len(result))
            b.metric("Flagged Unknown / Needs Review", n_unk)
            c.metric("Rejection threshold", round(float(M["tau"]), 3))
            st.bar_chart(result["Decision"].value_counts())
            st.dataframe(result, use_container_width=True)
            if "Label" in raw.columns:
                lab = raw.loc[result.index, "Label"].astype(str).str.strip()
                st.caption("True label in the file (rows) against the model decision (columns)")
                st.dataframe(pd.crosstab(lab, result["Decision"]))
            st.download_button("Download decisions as CSV", result.to_csv().encode(), "decisions.csv")

with tab2:
    st.write("Move the slider to see the trade-off. The threshold is a percentile of distances on "
             "**validation** data. Our final experiments use the 95th percentile. "
             "This explorer is for understanding only, it is not used to pick the final threshold.")
    pct = st.slider("Threshold percentile (validation)", 80.0, 99.9, 95.0, 0.1)
    t = float(np.percentile(M["dva"], pct))
    frr = float((M["dte"] > t).mean())
    far = float((M["dun"] <= t).mean())
    a, b, c = st.columns(3)
    a.metric("Threshold (distance)", round(t, 3))
    b.metric("FRR: known flows rejected", f"{frr:.1%}")
    c.metric("FAR: unknown attacks accepted", f"{far:.1%}")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    hi_x = float(np.percentile(np.r_[M["dte"], M["dun"]], 99))
    ax.hist(M["dte"], bins=60, range=(0, hi_x), alpha=0.6, density=True, label="Known (test)")
    ax.hist(M["dun"], bins=60, range=(0, hi_x), alpha=0.6, density=True, label="Unknown")
    ax.axvline(t, color="black", linestyle="--", label="Threshold")
    ax.set_xlabel("Distance to nearest prototype")
    ax.set_ylabel("Density")
    ax.legend()
    st.pyplot(fig)
    rows = []
    for cls in np.unique(M["lab_un"]):
        m = M["lab_un"] == cls
        rows.append({"Unknown class": cls, "Accepted as known (FAR)": round(float((M["dun"][m] <= t).mean()), 3)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab3:
    st.subheader("Mean results over 5 seeds")
    st.dataframe(pd.read_csv(BASE / "reports" / "results" / "results_flat.csv"), use_container_width=True)
    ab = BASE / "reports" / "results" / "ablation_no_encoder.csv"
    if ab.exists():
        st.subheader("Ablation: ProtoNet without the learned encoder (raw scaled features)")
        st.dataframe(pd.read_csv(ab).groupby("k")[["macro_f1", "bal_acc", "auroc", "frr", "far"]].mean().round(3))
    er = BASE / "reports" / "results" / "error_examples.csv"
    if er.exists():
        st.subheader("Error examples")
        st.dataframe(pd.read_csv(er), use_container_width=True)
    figs = sorted((BASE / "reports" / "figures").glob("*.png"))
    cols = st.columns(2)
    for i, fp in enumerate(figs):
        cols[i % 2].image(str(fp), caption=fp.stem, use_container_width=True)

with tab4:
    st.markdown("""
**Intended use:** classroom research demo for few-shot network attack classification with unknown-sample rejection.

**Data:** CIC-IDS2017 (Canadian Institute for Cybersecurity), flow features. Known classes: BENIGN, DoS Hulk,
PortScan, FTP-Patator, SSH-Patator. Unknown at test time: DDoS, DoS GoldenEye, Bot.

**Model:** Prototypical Network (5-shot, seed 0) with distance-based rejection. Threshold = 95th percentile of
validation distances. Preprocessing is fitted on training data only.

**Metrics:** macro-F1, balanced accuracy, AUROC for unknown detection, FAR, FRR.

**Known limits:** one dataset, subsampled classes, high false acceptance of unknown attacks
(many are accepted as BENIGN or DoS Hulk), synthetic lab traffic from 2017.
The sample file was drawn from the full dataset, so some of its rows were seen in training.
Reported results come only from the held-out experiments, not from this demo.
""")
