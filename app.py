import streamlit as st
import pandas as pd
import plotly.express as px

from src.io_utils import load_tidy_counts_csv
from src.simulate import simulate_rnaseq_tidy
from src.modeling import mean_var_by_gene, score_all_genes

st.set_page_config(page_title="RNA-Seq Count Model Explorer", layout="wide")

st.title("RNA-Seq Count Model Explorer: Poisson vs Negative Binomial (NB2)")
st.caption("Interactive demo for understanding overdispersion in RNA-seq count data.")

with st.sidebar:
    st.header("Controls")
    mode = st.radio("Choose data source", ["Sample dataset", "Simulated dataset", "Upload CSV"], index=0)

    st.markdown("---")
    st.subheader("Modeling limits (speed)")
    max_genes = st.slider("Max genes to score", 50, 500, 200, step=50)

def get_data():
    if mode == "Sample dataset":
        df = pd.read_csv("data/sample_counts_tidy.csv")
        # normalize columns to lower just in case
        df.columns = [c.lower() for c in df.columns]
        if "condition" not in df.columns:
            df["condition"] = "Unknown"
        return df

    if mode == "Simulated dataset":
        with st.sidebar:
            st.subheader("Simulation parameters")
            n_genes = st.slider("Genes", 50, 1000, 250, step=50)
            n_samples = st.slider("Samples", 6, 50, 12, step=2)
            alpha = st.slider("Dispersion α (overdispersion)", 0.01, 1.5, 0.25, step=0.01)
            effect = st.slider("Condition effect (log scale)", 0.0, 1.5, 0.4, step=0.05)
            seed = st.number_input("Random seed", min_value=1, max_value=9999, value=7, step=1)

        df = simulate_rnaseq_tidy(
            n_genes=int(n_genes),
            n_samples=int(n_samples),
            dispersion_alpha=float(alpha),
            condition_effect=float(effect),
            seed=int(seed),
        )
        return df

    # Upload mode
    up = st.file_uploader("Upload tidy counts CSV (gene, sample, count, optional condition)", type=["csv"])
    if up is None:
        st.info("Upload a CSV to begin, or switch to Sample/Simulated.")
        return None

    df = load_tidy_counts_csv(up)
    return df

df = get_data()
if df is None:
    st.stop()

# Basic preview
colA, colB = st.columns([2, 1], gap="large")
with colA:
    st.subheader("Data preview")
    st.dataframe(df.head(30), use_container_width=True)

with colB:
    st.subheader("Quick stats")
    st.metric("Rows", f"{len(df):,}")
    st.metric("Genes", f"{df['gene'].nunique():,}")
    st.metric("Samples", f"{df['sample'].nunique():,}")
    st.metric("Conditions", f"{df['condition'].nunique():,}")

st.markdown("---")

# Mean-Variance relationship
st.subheader("Mean–Variance (overdispersion check)")
stats = mean_var_by_gene(df)
fig_mv = px.scatter(
    stats,
    x="mean",
    y="var",
    hover_data=["gene", "n"],
    title="Gene-wise Mean vs Variance",
)
st.plotly_chart(fig_mv, use_container_width=True)

st.markdown("---")

# Model comparison
st.subheader("Model fit comparison (Poisson vs NB2)")
st.caption("Per-gene intercept-only GLMs. NB2 uses a method-of-moments α estimate per gene for a clean educational comparison.")

with st.spinner("Scoring genes (Poisson vs NB2)…"):
    scored = score_all_genes(df, max_genes=int(max_genes))

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Genes scored", f"{len(scored):,}")
with c2:
    st.metric("NB2 better (AIC)", f"{(scored['better_model']=='NB2').sum():,}")
with c3:
    pct = 100.0 * (scored["better_model"].eq("NB2").mean() if len(scored) else 0.0)
    st.metric("NB2 better (%)", f"{pct:.1f}%")

st.dataframe(scored.sort_values("nb_aic").head(50), use_container_width=True)

# AIC comparison plot
fig_aic = px.scatter(
    scored,
    x="poisson_aic",
    y="nb_aic",
    hover_data=["gene", "mean", "var", "alpha_est"],
    title="AIC comparison (lower is better)",
)
st.plotly_chart(fig_aic, use_container_width=True)

# Download results
st.markdown("### Download")
csv_bytes = scored.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download per-gene model comparison (CSV)",
    data=csv_bytes,
    file_name="rnaseq_poisson_vs_nb2_results.csv",
    mime="text/csv",
)
