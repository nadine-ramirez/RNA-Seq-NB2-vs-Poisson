import numpy as np
import pandas as pd
import statsmodels.api as sm

def mean_var_by_gene(df_tidy: pd.DataFrame) -> pd.DataFrame:
    stats = (
        df_tidy.groupby("gene")["count"]
        .agg(mean="mean", var="var", n="count")
        .reset_index()
    )
    # var can be NaN if n=1; fill with 0
    stats["var"] = stats["var"].fillna(0.0)
    return stats

def estimate_alpha_mom(mean: float, var: float) -> float:
    """
    Method-of-moments estimate for NB2 alpha:
    Var = mean + alpha*mean^2  => alpha = (var - mean) / mean^2
    """
    if mean <= 1e-12:
        return 1e-8
    alpha = (var - mean) / (mean ** 2)
    return float(max(alpha, 1e-8))

def fit_poisson_nb_for_gene(df_gene: pd.DataFrame) -> dict:
    """
    Fit intercept-only Poisson and NB (GLM NegativeBinomial with alpha estimated).
    We use intercept-only because this is an educational comparison / goodness-of-fit baseline.
    """
    y = df_gene["count"].values.astype(float)
    X = np.ones((len(y), 1))

    # Poisson GLM
    poisson_model = sm.GLM(y, X, family=sm.families.Poisson())
    poisson_res = poisson_model.fit()

    # NB2 GLM with alpha estimated from gene mean/var
    m = float(np.mean(y))
    v = float(np.var(y, ddof=1)) if len(y) > 1 else 0.0
    alpha = estimate_alpha_mom(m, v)

    nb_model = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha))
    nb_res = nb_model.fit()

    return {
        "poisson_aic": float(poisson_res.aic),
        "nb_aic": float(nb_res.aic),
        "poisson_llf": float(poisson_res.llf),
        "nb_llf": float(nb_res.llf),
        "alpha_est": float(alpha),
        "poisson_mu": float(np.exp(poisson_res.params[0])),
        "nb_mu": float(np.exp(nb_res.params[0])),
    }

def score_all_genes(df_tidy: pd.DataFrame, max_genes: int = 300) -> pd.DataFrame:
    """
    Fit per-gene models. Cap genes for speed in Streamlit.
    """
    genes = df_tidy["gene"].unique().tolist()[:max_genes]
    rows = []
    for g in genes:
        sub = df_tidy[df_tidy["gene"] == g]
        stats = fit_poisson_nb_for_gene(sub)
        m = float(sub["count"].mean())
        v = float(sub["count"].var(ddof=1)) if len(sub) > 1 else 0.0
        rows.append({
            "gene": g,
            "mean": m,
            "var": v,
            **stats,
            "better_model": "NB2" if stats["nb_aic"] < stats["poisson_aic"] else "Poisson",
        })
    return pd.DataFrame(rows)
