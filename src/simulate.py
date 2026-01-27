import numpy as np
import pandas as pd

def simulate_rnaseq_tidy(
    n_genes: int = 200,
    n_samples: int = 12,
    dispersion_alpha: float = 0.25,
    condition_effect: float = 0.4,
    seed: int = 7
) -> pd.DataFrame:
    """
    Simulate RNA-seq-like overdispersed counts using a Gamma-Poisson mixture (NB2-ish).
    alpha controls variance: Var(Y)=mu + alpha*mu^2
    """
    rng = np.random.default_rng(seed)

    genes = [f"GENE{i+1}" for i in range(n_genes)]
    samples = [f"S{i+1}" for i in range(n_samples)]

    # two conditions split
    cond = np.array(["Control"] * (n_samples // 2) + ["Treated"] * (n_samples - n_samples // 2))

    # gene base expression (mu) in log space
    log_mu = rng.normal(loc=3.0, scale=1.0, size=n_genes)  # ~ exp(3)=20-ish
    base_mu = np.exp(log_mu)

    # add differential effect on a subset of genes
    is_de = rng.random(n_genes) < 0.25
    de_multiplier = np.where(is_de, np.exp(condition_effect), 1.0)

    rows = []
    for gi, g in enumerate(genes):
        for si, s in enumerate(samples):
            mu = base_mu[gi] * (de_multiplier[gi] if cond[si] == "Treated" else 1.0)

            # Negative Binomial via Gamma-Poisson mixture:
            # lambda ~ Gamma(shape=1/alpha, scale=mu*alpha)
            alpha = max(dispersion_alpha, 1e-8)
            shape = 1.0 / alpha
            scale = mu * alpha
            lam = rng.gamma(shape=shape, scale=scale)

            y = rng.poisson(lam=lam)

            rows.append((g, s, cond[si], int(y)))

    df = pd.DataFrame(rows, columns=["gene", "sample", "condition", "count"])
    return df
