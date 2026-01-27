import pandas as pd

REQUIRED_TIDY_COLS = {"gene", "sample", "count"}
OPTIONAL_COLS = {"condition"}

def load_tidy_counts_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    cols = set(df.columns.str.lower())
    # normalize column names
    df.columns = [c.lower() for c in df.columns]

    missing = REQUIRED_TIDY_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV missing required columns: {sorted(missing)}. "
            f"Expected at least: {sorted(REQUIRED_TIDY_COLS)} "
            f"(optional: {sorted(OPTIONAL_COLS)})"
        )

    df = df.copy()
    df["count"] = pd.to_numeric(df["count"], errors="coerce")
    if df["count"].isna().any():
        raise ValueError("Column 'count' must be numeric (no blanks/strings).")

    if (df["count"] < 0).any():
        raise ValueError("Counts must be non-negative.")

    # condition optional; if missing, fill
    if "condition" not in df.columns:
        df["condition"] = "Unknown"

    # enforce string types
    df["gene"] = df["gene"].astype(str)
    df["sample"] = df["sample"].astype(str)
    df["condition"] = df["condition"].astype(str)

    return df

def tidy_to_wide(df_tidy: pd.DataFrame) -> pd.DataFrame:
    # wide = genes x samples with counts
    wide = df_tidy.pivot_table(index="gene", columns="sample", values="count", aggfunc="sum").fillna(0)
    wide = wide.reset_index()
    return wide
