#!/usr/bin/env python3
import os, argparse, warnings, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning)

def read_counts(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", compression="infer")
    if df.shape[1] >= 2:
        first = df.columns[0]
        # If the first column is mostly non-numeric, treat it as gene IDs
        if (~pd.to_numeric(df[first], errors="coerce").notna()).mean() > 0.5:
            df = df.set_index(first)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    return df  # genes x samples

def read_or_make_metadata(path_csv: str, sample_cols: list) -> pd.DataFrame:
    if os.path.exists(path_csv):
        md = pd.read_csv(path_csv)
        if "sample" not in md.columns or "group" not in md.columns:
            raise ValueError("metadata must have columns: sample,group[,batch]")
        return md
    # Auto-build minimal TCGA-style metadata: 01=tumor, 11=normal
    def tcga_group(s):
        m = re.search(r"-([0-9]{2})", s)
        code = m.group(1) if m else None
        if code == "01": return "tumor"
        if code == "11": return "normal"
        return "other"
    md = pd.DataFrame({"sample": sample_cols})
    md["group"] = md["sample"].apply(tcga_group)
    md["batch"] = md["sample"].str.slice(13, 16)  # crude center code
    return md

# size factors (DESeq2 median-ratio)
def geometric_mean(a, axis=0):
    a = np.asarray(a, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        loga = np.log(a)
    gm = np.exp(np.nanmean(np.where(np.isfinite(loga), loga, np.nan), axis=axis))
    gm[np.isnan(gm)] = 0.0
    return gm

def deseq2_size_factors(counts: pd.DataFrame) -> pd.Series:
    gmean = geometric_mean(counts.values, axis=1)
    valid = gmean > 0
    ratios = counts.loc[valid].div(gmean[valid], axis=0)
    sf = ratios.median(axis=0)
    sf[sf <= 0] = sf[sf > 0].median()
    return sf

# design matrices
def build_design(md: pd.DataFrame, group_col: str, ref_level: str = None, batch_col: str = None):
    df = md.copy()
    if ref_level is not None:
        cats = [ref_level] + [c for c in df[group_col].unique() if c != ref_level]
        df[group_col] = pd.Categorical(df[group_col], categories=cats, ordered=False)
    Xg = pd.get_dummies(df[[group_col]], drop_first=True)
    X = Xg.copy()
    if batch_col and batch_col in df.columns:
        Xb = pd.get_dummies(df[[batch_col]], drop_first=True)
        X = pd.concat([X, Xb], axis=1)
    X = sm.add_constant(X, has_constant="add")
    group_cols = [c for c in X.columns if c.startswith(group_col + "_")]
    return X, group_cols

# GLM helpers
def fit_glm_nb2(y, X, offset_log, alpha_init=1.0):
    fam = sm.families.NegativeBinomial(alpha=alpha_init)
    model = sm.GLM(y, X, family=fam, offset=offset_log)
    return model.fit(maxiter=100, disp=0)

def fit_glm_poisson(y, X, offset_log):
    model = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset_log)
    return model.fit(maxiter=100, disp=0)

def pearson_dispersion(res, family_var, mu, y):
    var = family_var(mu)
    chi = np.sum((y - mu)**2 / np.maximum(var, 1e-12))
    return chi / max(res.df_resid, 1)

def bh(p):
    ok = p.notna()
    out = pd.Series(np.nan, index=p.index)
    if ok.any():
        out.loc[ok] = multipletests(p.loc[ok], method="fdr_bh")[1]
    return out

# pipeline
def run(counts_path, metadata_path, outdir, group_col, ref_level=None, batch_col=None,
        min_total=10, max_genes=None):
    print("[RNASEQ] Starting…")
    os.makedirs(outdir, exist_ok=True)

    # Read data
    counts = read_counts(counts_path)                 # genes x samples
    md = read_or_make_metadata(metadata_path, counts.columns.tolist())
    common = [s for s in counts.columns if s in set(md["sample"])]
    counts = counts[common]
    md = md.set_index("sample").loc[common].reset_index()

    # Filter genes
    if min_total > 0:
        counts = counts.loc[counts.sum(axis=1) >= min_total]
    if max_genes and counts.shape[0] > max_genes:
        counts = counts.head(max_genes)

    # Size-factor offsets
    sf = deseq2_size_factors(counts)                       # index aligns to samples
    offset_log = np.asarray(np.log(sf.values), dtype=float).reshape(-1)
    bad = ~np.isfinite(offset_log)
    if bad.any():
        offset_log[bad] = 0.0
    assert offset_log.ndim == 1 and len(offset_log) == counts.shape[1], "offset length must match #samples"

    # Design (full/reduced). Clean floats, drop degenerate cols
    X_full, group_cols = build_design(md, group_col, ref_level, batch_col)
    X_red = X_full.drop(columns=group_cols) if group_cols else X_full.copy()

    X_full = X_full.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    X_red  = X_red .replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)

    keep_full = X_full.columns[X_full.var(axis=0) > 0]
    keep_red  = X_red.columns[X_red.var(axis=0)   > 0]
    X_full = X_full[keep_full]
    X_red  = X_red [keep_red]

    n = counts.shape[1]
    assert X_full.shape[0] == n and X_red.shape[0] == n, "Design rows must match samples"

    # per-gene fits
    rows = []
    skipped = 0
    for gene, row in counts.iterrows():
        y = row.to_numpy(dtype=float).reshape(-1)
        if (y < 0).any() or len(y) != n:
            skipped += 1
            rows.append({"gene": gene, "log2fc": np.nan, "wald_p_nb": np.nan,
                         "lrt_p_nb": np.nan, "wald_p_pois": np.nan,
                         "aic_nb": np.nan, "aic_pois": np.nan,
                         "delta_aic_nb_minus_pois": np.nan,
                         "pearson_disp_nb": np.nan, "pearson_disp_pois": np.nan})
            continue
        try:
            nb_full = fit_glm_nb2(y, X_full, offset_log, alpha_init=1.0)
            nb_red  = fit_glm_nb2(y, X_red,  offset_log, alpha_init=max(nb_full.scale, 1e-8))
        except Exception:
            skipped += 1
            rows.append({"gene": gene, "log2fc": np.nan, "wald_p_nb": np.nan,
                         "lrt_p_nb": np.nan, "wald_p_pois": np.nan,
                         "aic_nb": np.nan, "aic_pois": np.nan,
                         "delta_aic_nb_minus_pois": np.nan,
                         "pearson_disp_nb": np.nan, "pearson_disp_pois": np.nan})
            continue

        # Wald (single contrast or min across dummies)
        if len(group_cols) == 1:
            g = group_cols[0]
            beta, se = nb_full.params.get(g, np.nan), nb_full.bse.get(g, np.nan)
            z = beta / se if (se is not None and se > 0) else np.nan
            p_wald_nb = 2 * norm.sf(abs(z)) if np.isfinite(z) else np.nan
            log2fc = beta / np.log(2) if np.isfinite(beta) else np.nan
        elif len(group_cols) > 1:
            zs = []
            for c in group_cols:
                b, s = nb_full.params.get(c, np.nan), nb_full.bse.get(c, np.nan)
                zc = b / s if (np.isfinite(b) and s is not None and s > 0) else np.nan
                if np.isfinite(zc): zs.append(2 * norm.sf(abs(zc)))
            p_wald_nb = np.nanmin(zs) if len(zs) else np.nan
            log2fc = np.nan
        else:
            p_wald_nb = np.nan
            log2fc = np.nan

        # LRT (block test of all group dummies)
        lrt_nb = 2 * (nb_full.llf - nb_red.llf)
        df_nb  = X_full.shape[1] - X_red.shape[1]
        p_lrt_nb = chi2.sf(lrt_nb, df_nb) if (df_nb > 0 and np.isfinite(lrt_nb)) else np.nan

        # Pearson dispersion for NB
        mu_nb = nb_full.fittedvalues
        fam_nb = sm.families.NegativeBinomial(alpha=max(nb_full.scale, 1e-8)).variance
        pearson_nb = pearson_dispersion(nb_full, fam_nb, mu_nb, y)

     
        aic_pois = np.nan
        pearson_p = np.nan
        p_wald_p = np.nan
        try:
            poi_full = fit_glm_poisson(y, X_full, offset_log)
            mu_p = poi_full.fittedvalues
            fam_p = sm.families.Poisson().variance
            pearson_p = pearson_dispersion(poi_full, fam_p, mu_p, y)

            if len(group_cols) == 1:
                g = group_cols[0]
                beta_p, se_p = poi_full.params.get(g, np.nan), poi_full.bse.get(g, np.nan)
                z_p = beta_p / se_p if (se_p is not None and se_p > 0) else np.nan
                p_wald_p = 2 * norm.sf(abs(z_p)) if np.isfinite(z_p) else np.nan
            elif len(group_cols) > 1:
                zs_p = []
                for c in group_cols:
                    bp, sp = poi_full.params.get(c, np.nan), poi_full.bse.get(c, np.nan)
                    zp = bp / sp if (np.isfinite(bp) and sp is not None and sp > 0) else np.nan
                    if np.isfinite(zp): zs_p.append(2 * norm.sf(abs(zp)))
                p_wald_p = np.nanmin(zs_p) if len(zs_p) else np.nan

            aic_pois = poi_full.aic
        except Exception:
            # leaving poisson fields as NaN for this gene and continue
            pass

        rows.append({
            "gene": gene,
            "log2fc": log2fc,
            "wald_p_nb": p_wald_nb,
            "lrt_p_nb": p_lrt_nb,
            "wald_p_pois": p_wald_p,
            "aic_nb": nb_full.aic,
            "aic_pois": aic_pois,
            "delta_aic_nb_minus_pois": (nb_full.aic - aic_pois) if np.isfinite(aic_pois) else np.nan,
            "pearson_disp_nb": pearson_nb,
            "pearson_disp_pois": pearson_p
        })

    res = pd.DataFrame(rows).set_index("gene")
    res["padj_wald_nb"]   = bh(res["wald_p_nb"])
    res["padj_lrt_nb"]    = bh(res["lrt_p_nb"])
    res["padj_wald_pois"] = bh(res["wald_p_pois"])

    # Write tables
    res.to_csv(os.path.join(outdir, "de_benchmark_results.tsv"), sep="\t")
    res[res["padj_wald_nb"].notna()].sort_values("padj_wald_nb").head(50)\
        .to_csv(os.path.join(outdir, "top50_nb2_wald.tsv"), sep="\t")
    res[res["padj_wald_pois"].notna()].sort_values("padj_wald_pois").head(50)\
        .to_csv(os.path.join(outdir, "top50_poisson_wald.tsv"), sep="\t")

    # The figures output 
    if res["log2fc"].notna().any():
        plt.figure()
        plt.scatter(res["log2fc"], -np.log10(res["wald_p_nb"]), s=6, alpha=0.5)
        plt.axhline(-np.log10(0.05), ls="--", lw=1)
        plt.xlabel("log2 Fold Change (group vs ref) — NB2")
        plt.ylabel("-log10 p (Wald)")
        plt.title("Volcano (NB2 GLM, Wald p)")
        plt.savefig(os.path.join(outdir, "volcano_nb2_wald.png"), dpi=160, bbox_inches="tight")
        plt.close()

        base_mean = res.index.map(lambda g: counts.loc[g].mean() if g in counts.index else np.nan)
        base_mean = pd.to_numeric(base_mean, errors="coerce")
        plt.figure()
        plt.scatter(np.log2(base_mean + 1e-6), res["log2fc"], s=6, alpha=0.5)
        plt.xlabel("log2 mean count")
        plt.ylabel("log2 fold change (group vs ref)")
        plt.title("MA plot (NB2 GLM)")
        plt.savefig(os.path.join(outdir, "ma_plot_nb2.png"), dpi=160, bbox_inches="tight")
        plt.close()

    for name, col in [("NB2_Wald","wald_p_nb"), ("NB2_LRT","lrt_p_nb"), ("Poisson_Wald","wald_p_pois")]:
        vals = res[col].dropna().clip(1e-16, 1-1e-16)
        if len(vals) > 0:
            plt.figure()
            plt.hist(vals, bins=40)
            plt.xlabel(f"{name} p-values")
            plt.ylabel("Genes")
            plt.title(f"P-value histogram ({name})")
            plt.savefig(os.path.join(outdir, f"pval_hist_{name}.png"), dpi=160, bbox_inches="tight")
            plt.close()

    da = res["delta_aic_nb_minus_pois"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(da) > 0:
        plt.figure()
        plt.hist(da, bins=60)
        plt.xlabel("ΔAIC = AIC_NB − AIC_Poisson (negative favors NB)")
        plt.ylabel("Genes")
        plt.title("Model comparison per gene (GLM level)")
        plt.savefig(os.path.join(outdir, "aic_delta_hist_glm.png"), dpi=160, bbox_inches="tight")
        plt.close()

    if res[["pearson_disp_pois","pearson_disp_nb"]].dropna().shape[0] > 0:
        plt.figure()
        plt.scatter(res["pearson_disp_pois"], res["pearson_disp_nb"], s=6, alpha=0.5)
        plt.axvline(1.0, color="k", ls="--", lw=1); plt.axhline(1.0, color="k", ls="--", lw=1)
        plt.xlabel("Pearson dispersion (Poisson)")
        plt.ylabel("Pearson dispersion (NB2)")
        plt.title("Pearson residual dispersion (target ≈ 1)")
        plt.savefig(os.path.join(outdir, "pearson_dispersion_poisson_vs_nb.png"), dpi=160, bbox_inches="tight")
        plt.close()

    with open(os.path.join(outdir, "README_DE.txt"), "w") as f:
        f.write("NB2 vs Poisson GLM DE benchmark (with log(size factor) offset)\n")
        f.write(f"Genes tested: {res.shape[0]}\n")
        f.write(f"Significant (NB2 Wald, BH FDR<0.05): {(res['padj_wald_nb']<0.05).sum()}\n")
        f.write(f"Poisson fits available for: {res['aic_pois'].notna().sum()} genes\n")

    print("[RNASEQ] Done →", outdir)


def main():
    p = argparse.ArgumentParser(description="NB2 vs Poisson GLM DE with size-factor offsets")
    p.add_argument("--counts", required=True, help="genes x samples TSV/TSV.GZ")
    p.add_argument("--metadata", required=True, help="CSV: sample,group[,batch] (auto-made if missing)")
    p.add_argument("--outdir", required=True)
    p.add_argument("--group_col", default="group")
    p.add_argument("--ref_level", default=None)
    p.add_argument("--batch_col", default=None)
    p.add_argument("--min_total", type=int, default=10)
    p.add_argument("--max_genes", type=int, default=None)
    args = p.parse_args()
    run(args.counts, args.metadata, args.outdir, args.group_col, args.ref_level,
        args.batch_col, args.min_total, args.max_genes)


def _run_with_defaults():
    default_counts   = "/Users/nadineshill/Downloads/TCGA-BRCA.star_counts.tsv.gz"
    default_metadata = "/Users/nadineshill/Downloads/brca_samples.csv"
    default_outdir   = "/Users/nadineshill/Downloads/out_BRCA_DE"
    run(default_counts, default_metadata, default_outdir,
        group_col="group", ref_level="normal", batch_col="batch",
        min_total=10, max_genes=50000)

if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        _run_with_defaults()  
    else:
        main()                
