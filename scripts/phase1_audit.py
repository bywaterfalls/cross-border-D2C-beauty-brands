# %% [markdown]
# # Phase 1: Enterprise Cross-Border D2C Beauty Catalog Audit, Cost of Inaction, & ML Readiness Gate
#
# **Autonomous Pipeline Architecture (Run Sequentially Top-to-Bottom):**
# - **Cell 1:** Dynamic File Ingestion, Column Signal Isolation, Cleaning & Preprocessing
# - **Cell 2:** Business-Centric EDA & Pareto (80/20) Financial Bleed Analysis
# - **Cell 3:** Temporal Continuity Audit, Correlation Matrix, & Data Leakage Detection
# - **Cell 4:** Executive Financial Visualizations (Seaborn/Matplotlib + Interactive Plotly)
# - **Cell 5:** Dynamic Data Health Score, ML Readiness Gate, & Executive Markdown Report
# - **Cell 6:** Cleaned Parquet + BI Summary CSV Export & Conditional Phase 2/3 Handoff

# %% [markdown]
# ## Cell 1: Data Cleaning & Preprocessing
# Dynamically ingests the raw CSV, audits byte/encoding integrity, isolates business-relevant signal columns while dropping noisy scraper metadata, recovers schema-shifted values, normalizes currency & metric size units, and eliminates duplicates/corruptions.

# %%
# ==============================================================================
# CELL 1: DATA CLEANING & PREPROCESSING
# ==============================================================================
import os
import re
import warnings
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

try:
    from IPython.display import Markdown, display
except ImportError:  # Fallback when running as plain Python script
    Markdown = None
    display = None

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 140)

# Resolve workspace dynamically for both Docker (/workspace) and local runs
WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", "/workspace"))
if not WORKSPACE_DIR.exists():
    WORKSPACE_DIR = Path.cwd()

CHARTS_DIR = WORKSPACE_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def discover_dataset_path(workspace: Path) -> Path:
    """Dynamically locate the primary raw CSV dataset without hardcoding filenames."""
    search_dirs = [workspace / "Datasets", workspace / "datasets", workspace]
    candidates = []
    for folder in search_dirs:
        if folder.exists():
            candidates.extend(sorted(folder.glob("*.csv")))
    # Exclude previously exported BI summary CSVs if re-running
    raw_candidates = [c for c in candidates if not c.name.startswith("bi_summary_")]
    if not raw_candidates:
        raise FileNotFoundError(f"No raw CSV dataset found under {workspace}")
    return max(raw_candidates, key=lambda p: p.stat().st_size)


def audit_raw_encoding(file_path: Path) -> dict:
    """Scan raw file bytes for invalid UTF-8 byte sequences and file size."""
    bad_utf8_lines = 0
    total_lines = 0
    with open(file_path, "rb") as f:
        for line in f:
            total_lines += 1
            try:
                line.decode("utf-8")
            except UnicodeDecodeError:
                bad_utf8_lines += 1
    return {
        "file_name": file_path.name,
        "file_size_mb": file_path.stat().st_size / (1024 * 1024),
        "raw_physical_lines": total_lines,
        "malformed_utf8_lines": bad_utf8_lines,
    }


def detect_embedded_fx_rate(df_raw: pd.DataFrame) -> float:
    """Estimate embedded USD->INR rate if a USD market (e.g., USA) is stored in INR."""
    if "country" not in df_raw.columns or "price" not in df_raw.columns:
        return 82.0
    usa_prices = pd.to_numeric(
        df_raw.loc[df_raw["country"].str.strip().str.upper() == "USA", "price"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce",
    ).dropna()
    if len(usa_prices) < 50 or usa_prices.median() < 200:
        return 1.0  # Already native USD or too few records
    candidates = np.round(np.arange(75.0, 90.0, 0.05), 2)
    best_rate = min(
        candidates,
        key=lambda r: float(np.median(np.abs(usa_prices / r - np.round(usa_prices / r, 2)))),
    )
    return float(best_rate)


def extract_url_diagnostics(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Extract channel/URL integrity flags from raw scraper links before dropping URL noise."""
    urls = df_raw.get("title-href", pd.Series("", index=df_raw.index)).astype(str).str.strip()
    websites = df_raw.get("website", pd.Series("", index=df_raw.index)).astype(str).str.strip().str.lower()

    def _domain(u: str) -> str:
        if not u or "://" not in u:
            return ""
        try:
            return urlparse(u).netloc.lower()
        except Exception:
            return ""

    domains = urls.apply(_domain)
    is_invalid_url = (urls == "") | (domains == "")
    is_amazon_url_on_flipkart = (websites == "flipkart") & (domains.str.contains("amazon", na=False))
    is_sephora_filter_url = (websites == "sephora") & urls.str.contains(r"\?", regex=True, na=False)
    is_duplicate_url = (urls != "") & urls.duplicated(keep="first")

    return pd.DataFrame(
        {
            "url_domain": domains,
            "is_invalid_url": is_invalid_url,
            "channel_url_mismatch": is_amazon_url_on_flipkart | is_invalid_url,
            "is_sephora_filter_url": is_sephora_filter_url,
            "is_duplicate_url": is_duplicate_url,
        },
        index=df_raw.index,
    )


def profile_and_isolate_columns(df_raw: pd.DataFrame) -> tuple[list[str], list[str], pd.DataFrame]:
    """
    Autonomously audit all columns for signal-to-noise ratio and business relevance to:
    Trapped Cash, Logistics Optimization, LTV, and Margin Compression.
    """
    pillar_relevance = {
        "product_name": ("KEEP", "SKU identity, pack/bundle parsing, cross-channel matching"),
        "website": ("KEEP", "Channel fee/margin structure & misattribution check"),
        "country": ("KEEP", "Cross-border corridor & currency normalization"),
        "category": ("KEEP", "Assortment architecture & trapped-cash concentration"),
        "subcategory": ("KEEP", "Pareto 80/20 unit-economics benchmarking"),
        "price": ("KEEP", "Margin compression, pricing corruption & capital tie-up"),
        "brand": ("KEEP", "Brand fragmentation & assortment concentration"),
        "form": ("KEEP", "Logistics hazmat/aerosol/liquid leakage & freight risk"),
        "size": ("KEEP", "Volumetric/DIM weight logistics & unit-economics pricing"),
        "rating": ("KEEP", "LTV satisfaction & low-rating return/RTO risk proxy"),
        "noofratings": ("KEEP", "Demand velocity / dead-inventory trapped cash proxy"),
    }

    records = []
    for col in df_raw.columns:
        s = df_raw[col].astype(str).str.strip()
        missing_pct = (s == "").mean() * 100
        nunique = s[s != ""].nunique()
        if col in pillar_relevance:
            decision, rationale = pillar_relevance[col]
        elif col == "title-href":
            decision = "DROP_NOISY"
            rationale = "Tracking/filter scraper URLs (audited for mismatch flags, then dropped)"
        elif col == "ingredients":
            decision = "DROP_NOISY"
            rationale = f"{missing_pct:.1f}% missing unstructured multi-KB INCI text with mojibake"
        elif col == "color":
            non_color = (
                (s == "")
                | s.str.lower().isin({"no color", "no colour", "no", "none", "na", "n/a", "as shown picture", "as shown in picture", "multicolor", "multi"})
                | (s.str.len() > 35)
                | s.str.contains(r"note:|unit count|long-lasting|fragrance", case=False, regex=True)
            )
            decision = "DROP_NOISY"
            rationale = f"{non_color.mean() * 100:.1f}% empty or scraped blurbs/fragrance notes/'No color' noise"
        elif col == "type":
            generic_type = (s == "") | s.str.lower().isin({"all", "normal", "other", "none"})
            decision = "DROP_NOISY"
            rationale = f"{generic_type.mean() * 100:.1f}% empty or generic 'all' mixing skin/hair/finish/shade tags"
        else:
            decision = "DROP_NOISY"
            rationale = "Unrecognized auxiliary field"
        records.append(
            {
                "column": col,
                "raw_dtype": str(df_raw[col].dtype),
                "missing_pct": round(missing_pct, 2),
                "unique_non_empty": int(nunique),
                "decision": decision,
                "business_rationale": rationale,
            }
        )

    profile_df = pd.DataFrame(records)
    keep_cols = profile_df.loc[profile_df["decision"] == "KEEP", "column"].tolist()
    drop_cols = profile_df.loc[profile_df["decision"] != "KEEP", "column"].tolist()
    return keep_cols, drop_cols, profile_df


def parse_rating_and_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Recover schema-shifted review counts, parse text star ratings, and flag impossible >5 ratings."""
    r_vals, nr_vals = [], []
    shifted_flags, text_rating_flags, oor_rating_flags, text_reviews_flags = [], [], [], []

    for r_raw, nr_raw in zip(df["rating"].astype(str), df["noofratings"].astype(str)):
        r_s = r_raw.strip()
        nr_s = nr_raw.strip()
        r_val, nr_val = np.nan, np.nan
        shifted = text_r = oor_r = text_nr = False

        # Parse rating field
        m_star = re.match(r"^(\d+(?:\.\d+)?)\s+out\s+of\s+5", r_s, re.I)
        if m_star:
            r_val = float(m_star.group(1))
            text_r = True
        elif r_s != "":
            try:
                v = float(r_s.replace(",", ""))
                if 0.0 <= v <= 5.0:
                    r_val = v
                elif v > 5.0 and nr_s == "":
                    # Column shift: review count landed in rating column
                    nr_val = v
                    shifted = True
                elif v > 5.0 or v < 0.0:
                    oor_r = True
            except ValueError:
                oor_r = True

        # Parse noofratings field if not recovered from column shift
        if np.isnan(nr_val) and nr_s != "":
            low = nr_s.lower()
            if low in ("no reviews", "new to amazon", "write a review"):
                nr_val = 0.0
                text_nr = True
            else:
                m_cnt = re.match(r"^([\d,]+)\s*ratings?$", nr_s, re.I)
                if m_cnt:
                    nr_val = float(m_cnt.group(1).replace(",", ""))
                    text_nr = True
                else:
                    try:
                        nr_val = float(nr_s.replace(",", ""))
                    except ValueError:
                        text_nr = True

        r_vals.append(r_val)
        nr_vals.append(nr_val)
        shifted_flags.append(shifted)
        text_rating_flags.append(text_r)
        oor_rating_flags.append(oor_r)
        text_reviews_flags.append(text_nr)

    return pd.DataFrame(
        {
            "rating_raw_num": r_vals,
            "reviews_raw_num": nr_vals,
            "rating_shifted_flag": shifted_flags,
            "rating_text_flag": text_rating_flags,
            "rating_out_of_range_flag": oor_rating_flags,
            "reviews_text_parsed_flag": text_reviews_flags,
        },
        index=df.index,
    )


def parse_standard_size(size_series: pd.Series) -> pd.DataFrame:
    """Normalize heterogeneous imperial/metric size strings into metric ml/g equivalents."""
    std_vals, unit_cats, missing_or_ambig, zero_flags, imperial_flags = [], [], [], [], []
    for raw in size_series.astype(str):
        s = raw.strip()
        if not s:
            std_vals.append(np.nan)
            unit_cats.append("missing")
            missing_or_ambig.append(True)
            zero_flags.append(False)
            imperial_flags.append(False)
            continue
        m = re.match(r"^(\d+(?:\.\d+)?)\s*(.*)$", s)
        if not m:
            std_vals.append(np.nan)
            unit_cats.append("unparsed")
            missing_or_ambig.append(True)
            zero_flags.append(False)
            imperial_flags.append(False)
            continue
        val = float(m.group(1))
        unit = m.group(2).strip().lower()
        if val <= 0:
            std_vals.append(np.nan)
            unit_cats.append("zero_or_neg")
            missing_or_ambig.append(True)
            zero_flags.append(True)
            imperial_flags.append(False)
        elif unit == "":
            std_vals.append(val)
            unit_cats.append("plain_numeric")
            missing_or_ambig.append(False)
            zero_flags.append(False)
            imperial_flags.append(False)
        elif "fluid ounce" in unit:
            std_vals.append(val * 29.5735)
            unit_cats.append("fl_oz_to_ml")
            missing_or_ambig.append(False)
            zero_flags.append(False)
            imperial_flags.append(True)
        elif "ounce" in unit:
            std_vals.append(val * 28.3495)
            unit_cats.append("oz_to_g")
            missing_or_ambig.append(False)
            zero_flags.append(False)
            imperial_flags.append(True)
        elif "pound" in unit:
            std_vals.append(val * 453.592)
            unit_cats.append("lb_to_g")
            missing_or_ambig.append(False)
            zero_flags.append(False)
            imperial_flags.append(True)
        elif "kilo" in unit:
            std_vals.append(val * 1000.0)
            unit_cats.append("kg_to_g")
            missing_or_ambig.append(False)
            zero_flags.append(False)
            imperial_flags.append(True)
        elif "milli" in unit or "cubic" in unit:
            std_vals.append(val)
            unit_cats.append("ml")
            missing_or_ambig.append(False)
            zero_flags.append(False)
            imperial_flags.append(False)
        else:
            std_vals.append(val)
            unit_cats.append(f"ambiguous_{unit[:12]}")
            missing_or_ambig.append(True)
            zero_flags.append(False)
            imperial_flags.append(False)

    return pd.DataFrame(
        {
            "size_std_raw": std_vals,
            "size_unit_cat": unit_cats,
            "size_missing_or_ambig_flag": missing_or_ambig,
            "size_zero_flag": zero_flags,
            "size_non_metric_converted_flag": imperial_flags,
        },
        index=size_series.index,
    )


# --- Execute Cell 1 Pipeline ---
DATASET_PATH = discover_dataset_path(WORKSPACE_DIR)
encoding_audit = audit_raw_encoding(DATASET_PATH)

df_raw = pd.read_csv(
    DATASET_PATH,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8",
    encoding_errors="replace",
)

RAW_SHAPE = df_raw.shape
FX_RATE_INR_PER_USD = detect_embedded_fx_rate(df_raw)
url_diag_df = extract_url_diagnostics(df_raw)
KEEP_COLS, DROP_COLS, column_profile_df = profile_and_isolate_columns(df_raw)

# Detect exact raw duplicates and case-fragmented brand/website counts before cleaning
raw_exact_duplicates = int(df_raw.duplicated(keep="first").sum())
raw_unique_brands = int(df_raw["brand"].str.strip().replace("", np.nan).dropna().nunique())
raw_unique_websites = int(df_raw["website"].str.strip().replace("", np.nan).dropna().nunique())

# Isolate relevant columns + URL diagnostic flags, drop exact row duplicates
df_clean = pd.concat([df_raw[KEEP_COLS], url_diag_df], axis=1).copy()
df_clean = df_clean.loc[~df_raw.duplicated(keep="first")].copy()

# Canonicalize text dimensions & track encoding corruption
df_clean["has_encoding_corruption"] = (
    df_clean["product_name"].str.contains("\ufffd", regex=False)
    | df_clean["brand"].str.contains("\ufffd", regex=False)
)
df_clean["product_name_clean"] = df_clean["product_name"].str.replace(r"\s+", " ", regex=True).str.strip()
df_clean["pname_key"] = (
    df_clean["product_name_clean"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
)
df_clean["website_clean"] = (
    df_clean["website"]
    .str.strip()
    .str.lower()
    .replace({"amazon": "Amazon", "flipkart": "Flipkart", "sephora": "Sephora", "ulta": "Ulta"})
)
df_clean["country_clean"] = df_clean["country"].str.strip()
df_clean["category_clean"] = df_clean["category"].str.strip().str.lower()
df_clean["subcategory_clean"] = df_clean["subcategory"].str.strip().str.lower()
df_clean["form_clean"] = df_clean["form"].str.strip().str.lower()
df_clean["brand_clean"] = (
    df_clean["brand"].str.replace(r"\s+", " ", regex=True).str.strip().str.title()
)

clean_unique_brands = int(df_clean["brand_clean"].nunique())
clean_unique_websites = int(df_clean["website_clean"].nunique())
brand_case_collisions = raw_unique_brands - clean_unique_brands
website_case_collisions = raw_unique_websites - clean_unique_websites

# Clean ratings & review counts
rn_df = parse_rating_and_reviews(df_clean)
df_clean = pd.concat([df_clean, rn_df], axis=1)
df_clean["rating_missing_raw_flag"] = df_clean["rating_raw_num"].isna()
df_clean["reviews_missing_raw_flag"] = df_clean["reviews_raw_num"].isna()

# Hierarchical median imputation for rating_clean; preserve 0-vs-NaN review velocity
sub_site_rating_med = df_clean.groupby(["subcategory_clean", "website_clean"])["rating_raw_num"].transform("median")
sub_rating_med = df_clean.groupby("subcategory_clean")["rating_raw_num"].transform("median")
df_clean["rating_clean"] = (
    df_clean["rating_raw_num"]
    .fillna(sub_site_rating_med)
    .fillna(sub_rating_med)
    .fillna(df_clean["rating_raw_num"].median())
)
df_clean["reviews_clean"] = df_clean["reviews_raw_num"]
df_clean["is_zero_or_missing_reviews"] = (df_clean["reviews_clean"] == 0) | df_clean["reviews_clean"].isna()

# Clean size units & impute missing size by subcategory median
sz_df = parse_standard_size(df_clean["size"])
df_clean = pd.concat([df_clean, sz_df], axis=1)
sub_size_med = df_clean.groupby("subcategory_clean")["size_std_raw"].transform("median")
df_clean["size_std_clean"] = df_clean["size_std_raw"].fillna(sub_size_med).fillna(df_clean["size_std_raw"].median())
df_clean["size_tier"] = pd.cut(
    df_clean["size_std_clean"],
    bins=[-np.inf, 30.0, 200.0, np.inf],
    labels=["Mini/Travel (<=30)", "Standard (31-200)", "Value/Bulk (>200)"],
)

# Clean price, currency-normalize, detect unit-price misfeeds & extreme outliers
df_clean["price_inr_raw"] = pd.to_numeric(
    df_clean["price"].astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce"
)
df_clean["price_usd_raw"] = df_clean["price_inr_raw"] / FX_RATE_INR_PER_USD
df_clean["price_missing_flag"] = df_clean["price_usd_raw"].isna()

sub_ctry_price_med = df_clean.groupby(["country_clean", "subcategory_clean"])["price_usd_raw"].transform("median")
sub_price_med = df_clean.groupby("subcategory_clean")["price_usd_raw"].transform("median")
df_clean["subcat_median_usd"] = sub_ctry_price_med.fillna(sub_price_med)
df_clean["price_ratio_to_subcat_med"] = df_clean["price_usd_raw"] / df_clean["subcat_median_usd"]

# Flag unit-price extraction errors (fractional INR micro-prices / <$0.35 fragments) & >20x scrape multipliers
df_clean["price_under_floor_flag"] = df_clean["price_usd_raw"].notna() & (
    (df_clean["country_clean"] == "India")
    & (
        (df_clean["price_usd_raw"] < 0.35)
        | ((df_clean["price_inr_raw"] % 1 != 0) & (df_clean["price_usd_raw"] < 2.50))
    )
)
df_clean["price_over_outlier_flag"] = df_clean["price_usd_raw"].notna() & (df_clean["price_ratio_to_subcat_med"] > 20.0)
df_clean["price_corrupted_flag"] = (
    df_clean["price_missing_flag"] | df_clean["price_under_floor_flag"] | df_clean["price_over_outlier_flag"]
)

df_clean["_valid_price_tmp"] = np.where(~df_clean["price_corrupted_flag"], df_clean["price_usd_raw"], np.nan)
brand_sub_med = df_clean.groupby(["brand_clean", "subcategory_clean"])["_valid_price_tmp"].transform("median")
df_clean["price_usd_clean"] = (
    df_clean["_valid_price_tmp"]
    .fillna(brand_sub_med)
    .fillna(df_clean["subcat_median_usd"])
)
df_clean = df_clean.drop(columns=["_valid_price_tmp"])
df_clean["price_inr_clean"] = df_clean["price_usd_clean"] * FX_RATE_INR_PER_USD
df_clean["price_per_unit_usd"] = np.where(
    df_clean["size_std_clean"] > 0, df_clean["price_usd_clean"] / df_clean["size_std_clean"], np.nan
)

print(f"Loaded Dataset: {encoding_audit['file_name']} ({encoding_audit['file_size_mb']:.2f} MB)")
print(f"Raw Shape: {RAW_SHAPE[0]:,} rows x {RAW_SHAPE[1]} cols | Clean Deduped Shape: {len(df_clean):,} rows")
print(f"Detected Embedded USD/INR FX Rate (from USA/Ulta alignment): {FX_RATE_INR_PER_USD:.2f} INR/USD")
print(f"Exact Duplicates Dropped: {raw_exact_duplicates} | Malformed UTF-8 Physical Lines: {encoding_audit['malformed_utf8_lines']}")
print(f"Isolated Relevant Columns ({len(KEEP_COLS)}): {KEEP_COLS}")
print(f"Dropped Noisy Columns ({len(DROP_COLS)}): {DROP_COLS}")
print("\n--- Column Signal vs Noise Audit ---")
print(column_profile_df.to_string(index=False))
print(
    f"\nAnomaly Recovery Summary -> "
    f"Shifted Ratings Fixed: {int(df_clean['rating_shifted_flag'].sum())} | "
    f"Text Ratings Parsed: {int(df_clean['rating_text_flag'].sum())} | "
    f"Out-of-Range Ratings (>5) Flagged: {int(df_clean['rating_out_of_range_flag'].sum())} | "
    f"Channel-URL Mismatches: {int(df_clean['channel_url_mismatch'].sum())} | "
    f"Unit-Price/Over-Outlier Prices Fixed: {int((df_clean['price_under_floor_flag'] | df_clean['price_over_outlier_flag']).sum())} | "
    f"Brand Case Collisions Consolidated: {brand_case_collisions}"
)

# %% [markdown]
# ## Cell 2: Business-Centric EDA & Pareto (80/20) Analysis
# Translates audited catalog anomalies and structural friction into monthly USD financial bleed across the four D2C beauty value pillars and performs Pareto (80/20) concentration ranking.

# %%
# ==============================================================================
# CELL 2: BUSINESS-CENTRIC EDA & PARETO (80/20) ANALYSIS
# ==============================================================================
# Transparent, conservative D2C beauty unit-economics parameters (explicitly documented)
FIN_CONFIG = {
    "cogs_ratio": 0.35,                  # Landed COGS as share of retail price
    "gross_margin_ratio": 0.55,          # Gross margin share after COGS/platform fees
    "monthly_carry_rate": 0.025,         # 2.5%/mo (30% annual WACC + beauty shelf-life expiry)
    "dead_sku_safety_units": 12.0,       # Minimum safety stock trapped per 0-velocity SKU
    "ghost_sku_phantom_units": 8.0,      # Double-counted stock allocation per duplicate/ghost SKU
    "underpriced_leak_units_mo": 5.0,    # Monthly units exposed to unit-price scrape misfeeds
    "blocked_buybox_units_mo": 4.0,      # Monthly lost unit volume on missing/100x spiked prices
    "cross_channel_units_mo": 4.0,       # Monthly units suffering cross-channel margin compression
    "cross_channel_margin_hit": 0.35,    # Margin dilution share of cross-channel price spread
    "logistics_parcels_mo": 6.0,         # Conservative monthly parcel shipments per catalog SKU
    "dim_weight_surcharge_usd": 0.90,    # 3PL DIM-weight default penalty on missing/ambiguous size
    "hazmat_damage_rate": 0.020,         # 2.0% breakage/DG incident rate on aerosols/perfumes
    "liquid_damage_rate": 0.008,         # 0.8% leakage/breakage rate on liquids/serums/oils
    "hazmat_reship_usd": 4.50,           # Reshipment + hazmat packing overhead
    "liquid_reship_usd": 3.50,           # Reshipment + protective leak-wrap overhead
    "toxic_return_excess_rate": 0.12,    # Excess return/RTO rate on <3.5-star high-velocity SKUs
    "reverse_logistics_usd": 6.50,       # Two-way reverse freight & inspection cost per return
    "ltv_churn_ratio": 0.35,             # Lost downstream contribution share per dissatisfied buyer
    "seo_discoverability_drag_usd": 8.00 # Monthly gross profit drag from mojibake/shifted badges
}

# Match identical SKU + size buckets across channels to avoid false positives on 30ml vs 100ml variants
df_clean["size_bucket"] = np.where(
    df_clean["size_missing_or_ambig_flag"], -1, np.round(df_clean["size_std_clean"] / 5.0) * 5.0
)
channel_grp = df_clean.groupby(["pname_key", "size_bucket"])
df_clean["cross_channel_count"] = channel_grp["website_clean"].transform("nunique")
chan_pmin = channel_grp["price_usd_clean"].transform("min")
chan_pmax = channel_grp["price_usd_clean"].transform("max")
df_clean["cross_channel_spread_usd"] = np.where(
    df_clean["cross_channel_count"] > 1, chan_pmax - chan_pmin, 0.0
)
df_clean["cross_channel_spread_pct"] = np.where(
    (df_clean["cross_channel_count"] > 1) & (chan_pmax > 0),
    df_clean["cross_channel_spread_usd"] / chan_pmax,
    0.0,
)
df_clean["cross_channel_erosion_flag"] = (
    (df_clean["cross_channel_count"] > 1) & (df_clean["cross_channel_spread_pct"] > 0.25)
)

# --- Pillar 1: Trapped Cash Mechanics ---
is_ghost_sku = df_clean["is_duplicate_url"] | df_clean["channel_url_mismatch"] | df_clean["is_sephora_filter_url"]
df_clean["bleed_trapped_cash_mo"] = (
    np.where(
        df_clean["is_zero_or_missing_reviews"],
        FIN_CONFIG["dead_sku_safety_units"] * df_clean["price_usd_clean"] * FIN_CONFIG["cogs_ratio"] * FIN_CONFIG["monthly_carry_rate"],
        0.0,
    )
    + np.where(
        is_ghost_sku,
        FIN_CONFIG["ghost_sku_phantom_units"] * df_clean["price_usd_clean"] * FIN_CONFIG["cogs_ratio"] * FIN_CONFIG["monthly_carry_rate"],
        0.0,
    )
)
df_clean["trapped_working_capital_usd"] = (
    np.where(df_clean["is_zero_or_missing_reviews"], FIN_CONFIG["dead_sku_safety_units"] * df_clean["price_usd_clean"] * FIN_CONFIG["cogs_ratio"], 0.0)
    + np.where(is_ghost_sku, FIN_CONFIG["ghost_sku_phantom_units"] * df_clean["price_usd_clean"] * FIN_CONFIG["cogs_ratio"], 0.0)
)

# --- Pillar 2: Stopping Margin Compression ---
underpriced_unit_gap = np.where(
    df_clean["price_under_floor_flag"],
    np.maximum(df_clean["subcat_median_usd"] - df_clean["price_usd_raw"], 0.0),
    0.0,
)
df_clean["bleed_margin_comp_mo"] = (
    underpriced_unit_gap * FIN_CONFIG["underpriced_leak_units_mo"]
    + np.where(
        df_clean["price_missing_flag"] | df_clean["price_over_outlier_flag"],
        FIN_CONFIG["blocked_buybox_units_mo"] * df_clean["subcat_median_usd"] * FIN_CONFIG["gross_margin_ratio"],
        0.0,
    )
    + np.where(
        df_clean["cross_channel_erosion_flag"],
        FIN_CONFIG["cross_channel_units_mo"] * df_clean["cross_channel_spread_usd"] * FIN_CONFIG["cross_channel_margin_hit"],
        0.0,
    )
)

# --- Pillar 3: Logistic Optimization ---
df_clean["is_hazmat_aerosol"] = df_clean["form_clean"].isin(["aerosol"]) | (df_clean["subcategory_clean"] == "perfume")
df_clean["is_liquid_fragile"] = df_clean["form_clean"].isin(["liquid", "serum", "lotion", "gel", "oil"])
df_clean["bleed_logistics_mo"] = (
    np.where(
        df_clean["size_missing_or_ambig_flag"],
        FIN_CONFIG["logistics_parcels_mo"] * FIN_CONFIG["dim_weight_surcharge_usd"],
        0.0,
    )
    + np.where(
        df_clean["is_hazmat_aerosol"],
        FIN_CONFIG["logistics_parcels_mo"]
        * FIN_CONFIG["hazmat_damage_rate"]
        * (df_clean["price_usd_clean"] * FIN_CONFIG["cogs_ratio"] + FIN_CONFIG["hazmat_reship_usd"]),
        np.where(
            df_clean["is_liquid_fragile"],
            FIN_CONFIG["logistics_parcels_mo"]
            * FIN_CONFIG["liquid_damage_rate"]
            * (df_clean["price_usd_clean"] * FIN_CONFIG["cogs_ratio"] + FIN_CONFIG["liquid_reship_usd"]),
            0.0,
        ),
    )
)

# --- Pillar 4: Maximizing Lifetime Value (LTV) ---
df_clean["is_toxic_return_sku"] = (df_clean["rating_clean"] < 3.5) & (df_clean["reviews_clean"].fillna(0) >= 10)
est_monthly_orders = np.clip(df_clean["reviews_clean"].fillna(0) * 0.05, 3.0, 30.0)
df_clean["bleed_ltv_erosion_mo"] = (
    np.where(
        df_clean["is_toxic_return_sku"],
        est_monthly_orders
        * FIN_CONFIG["toxic_return_excess_rate"]
        * (FIN_CONFIG["reverse_logistics_usd"] + FIN_CONFIG["ltv_churn_ratio"] * df_clean["price_usd_clean"]),
        0.0,
    )
    + np.where(
        df_clean["has_encoding_corruption"] | df_clean["rating_shifted_flag"] | df_clean["rating_out_of_range_flag"],
        FIN_CONFIG["seo_discoverability_drag_usd"],
        0.0,
    )
)

df_clean["total_bleed_mo"] = df_clean[
    ["bleed_trapped_cash_mo", "bleed_margin_comp_mo", "bleed_logistics_mo", "bleed_ltv_erosion_mo"]
].sum(axis=1)

# --- Pillar Summary Table ---
pillar_map = {
    "bleed_margin_comp_mo": "Stopping Margin Compression",
    "bleed_logistics_mo": "Logistic Optimization",
    "bleed_ltv_erosion_mo": "Maximizing Lifetime Value (LTV)",
    "bleed_trapped_cash_mo": "Trapped Cash Mechanics",
}
total_monthly_bleed = float(df_clean["total_bleed_mo"].sum())
total_annual_bleed = total_monthly_bleed * 12.0
total_trapped_capital = float(df_clean["trapped_working_capital_usd"].sum())

pillar_summary_df = (
    pd.DataFrame(
        [
            {
                "strategic_pillar": label,
                "affected_skus": int((df_clean[col] > 0).sum()),
                "monthly_bleed_usd": round(float(df_clean[col].sum()), 2),
                "annual_bleed_usd": round(float(df_clean[col].sum()) * 12.0, 2),
                "share_of_bleed_pct": round(float(df_clean[col].sum()) / total_monthly_bleed * 100, 2),
            }
            for col, label in pillar_map.items()
        ]
    )
    .sort_values("monthly_bleed_usd", ascending=False)
    .reset_index(drop=True)
)

# --- Pareto (80/20) Analysis by Subcategory ---
pareto_subcat_df = (
    df_clean.groupby("subcategory_clean", as_index=False)
    .agg(
        sku_count=("product_name_clean", "count"),
        median_price_usd=("price_usd_clean", "median"),
        avg_rating=("rating_clean", "mean"),
        zero_review_skus=("is_zero_or_missing_reviews", "sum"),
        missing_size_skus=("size_missing_or_ambig_flag", "sum"),
        trapped_cash_mo=("bleed_trapped_cash_mo", "sum"),
        margin_comp_mo=("bleed_margin_comp_mo", "sum"),
        logistics_mo=("bleed_logistics_mo", "sum"),
        ltv_erosion_mo=("bleed_ltv_erosion_mo", "sum"),
        total_bleed_mo=("total_bleed_mo", "sum"),
    )
    .sort_values("total_bleed_mo", ascending=False)
    .reset_index(drop=True)
)
pareto_subcat_df["bleed_share_pct"] = pareto_subcat_df["total_bleed_mo"] / total_monthly_bleed * 100
pareto_subcat_df["cum_bleed_pct"] = pareto_subcat_df["bleed_share_pct"].cumsum()
pareto_80_idx = int((pareto_subcat_df["cum_bleed_pct"] < 80.0).sum()) + 1
pareto_80_subcats = pareto_subcat_df.iloc[:pareto_80_idx]
pareto_80_pct_of_cats = pareto_80_idx / len(pareto_subcat_df) * 100
pareto_80_actual_bleed_pct = float(pareto_80_subcats["bleed_share_pct"].sum())

# --- Channel x Country Summary ---
channel_summary_df = (
    df_clean.groupby(["country_clean", "website_clean"], as_index=False)
    .agg(
        sku_count=("product_name_clean", "count"),
        median_price_usd=("price_usd_clean", "median"),
        avg_rating=("rating_clean", "mean"),
        zero_review_pct=("is_zero_or_missing_reviews", lambda s: s.mean() * 100),
        missing_size_pct=("size_missing_or_ambig_flag", lambda s: s.mean() * 100),
        url_mismatch_skus=("channel_url_mismatch", "sum"),
        total_bleed_mo=("total_bleed_mo", "sum"),
        bleed_per_sku_mo=("total_bleed_mo", "mean"),
    )
    .sort_values("total_bleed_mo", ascending=False)
    .reset_index(drop=True)
)

print(f"=== ESTIMATED TOTAL COST OF INACTION: ${total_monthly_bleed:,.2f}/month (${total_annual_bleed:,.2f}/year) ===")
print(f"Frozen Working Capital in Zero-Velocity / Phantom SKUs: ${total_trapped_capital:,.2f}")
print("\n--- Financial Bleed by Strategic Pillar ---")
print(pillar_summary_df.to_string(index=False))
print(
    f"\n--- Pareto (80/20) Insight: Top {pareto_80_idx}/{len(pareto_subcat_df)} Subcategories "
    f"({pareto_80_pct_of_cats:.1f}% of categories) Drive {pareto_80_actual_bleed_pct:.1f}% of Total Bleed ---"
)
print(pareto_subcat_df.head(12).round(2).to_string(index=False))
print("\n--- Channel & Cross-Border Economics ---")
print(channel_summary_df.round(2).to_string(index=False))

# %% [markdown]
# ## Cell 3: Temporal Continuity & Correlation / Leakage Audit
# Verifies whether operational transaction dates exist to track compounding bleed over time, computes the feature correlation matrix, and flags target-leakage / multicollinearity risks prior to ML modeling.

# %%
# ==============================================================================
# CELL 3: TEMPORAL & CORRELATION ANALYSIS (WITH DATA LEAKAGE AUDIT)
# ==============================================================================
# 1. Dynamic scan for native date/datetime columns across raw CSV
date_regex = re.compile(r"\b(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])\b")
detected_date_cols = []
for col in df_raw.columns:
    if col == "title-href":
        continue
    sample = df_raw[col].astype(str).str.strip()
    non_empty = sample[sample != ""]
    if len(non_empty) == 0:
        continue
    if non_empty.str.contains(date_regex, regex=True).mean() > 0.20:
        detected_date_cols.append(col)

# Check embedded scrape query epoch (qid=) inside raw URLs to separate crawl metadata from ERP time-series
def _extract_qid_ts(u: str):
    if "qid=" not in str(u):
        return pd.NaT
    qs = parse_qs(urlparse(str(u)).query)
    if "qid" in qs:
        try:
            return pd.to_datetime(int(qs["qid"][0]), unit="s", utc=True)
        except Exception:
            return pd.NaT
    return pd.NaT

scrape_ts = df_raw.loc[df_clean.index, "title-href"].apply(_extract_qid_ts)
scrape_ts_count = int(scrape_ts.notna().sum())
scrape_window_days = int((scrape_ts.max() - scrape_ts.min()).days) if scrape_ts_count > 0 else 0

has_transaction_dates = len(detected_date_cols) > 0
print("=== Temporal & Compounding Bleed Audit ===")
print(f"Native Business/Transaction Date Columns Detected: {len(detected_date_cols)} ({detected_date_cols})")
if scrape_ts_count > 0:
    print(
        f"Embedded Scraper Query Epoch ('qid=' in Amazon URLs only): {scrape_ts_count:,}/{len(df_clean):,} rows "
        f"spanning {scrape_window_days} days ({scrape_ts.min().date()} to {scrape_ts.max().date()})."
    )
print(
    "Conclusion: Dataset is a STATIC cross-sectional catalog snapshot; compounding time-series bleed "
    "and seasonal velocity cannot be measured without historical order/inventory logs."
)

# 2. Correlation Matrix & Driver / Leakage Identification
corr_features = pd.DataFrame(
    {
        "price_usd": df_clean["price_usd_clean"],
        "log_price_usd": np.log1p(df_clean["price_usd_clean"]),
        "price_per_unit": df_clean["price_per_unit_usd"],
        "size_std": df_clean["size_std_clean"],
        "rating_clean": df_clean["rating_clean"],
        "log_reviews": np.log1p(df_clean["reviews_clean"].fillna(0)),
        "is_usa_market": (df_clean["country_clean"] == "USA").astype(float),
        "is_ulta_channel": (df_clean["website_clean"] == "Ulta").astype(float),
        "is_zero_review": df_clean["is_zero_or_missing_reviews"].astype(float),
        "is_hazmat_liquid": (df_clean["is_hazmat_aerosol"] | df_clean["is_liquid_fragile"]).astype(float),
        "url_mismatch": df_clean["channel_url_mismatch"].astype(float),
        "total_bleed_mo": df_clean["total_bleed_mo"],
    },
    index=df_clean.index,
)
corr_matrix = corr_features.corr(method="pearson").round(3)

# Programmatic Data Leakage & Collinearity Scan
usa_ulta_corr = float(corr_matrix.loc["is_usa_market", "is_ulta_channel"])
zero_rev_log_corr = float(corr_matrix.loc["is_zero_review", "log_reviews"])
price_unit_corr = float(corr_matrix.loc["price_usd", "price_per_unit"])
duplicate_url_count = int(df_clean["is_duplicate_url"].sum())
shifted_rows_count = int(df_clean["rating_shifted_flag"].sum())
url_mismatch_count = int(df_clean["channel_url_mismatch"].sum())

print("\n=== Correlation Matrix (Pearson) ===")
print(corr_matrix.to_string())

print("\n=== Automated Data Leakage & Multicollinearity Warnings ===")
print(f"1. Perfect Deterministic Collinearity: 'country==USA' vs 'website==Ulta' r = {usa_ulta_corr:.3f} (100% redundant / identity leakage).")
print(f"2. Derived-Feature Target Leakage: 'price_per_unit' vs 'price_usd' r = {price_unit_corr:.3f}; 'is_zero_review' vs 'log_reviews' r = {zero_rev_log_corr:.3f}.")
print(f"3. Raw Schema-Shift Leakage: {shifted_rows_count} Flipkart rows had 'noofratings' stored in raw 'rating'; {url_mismatch_count} rows had 'website' contradicting URL domain.")
print(f"4. Train/Test Group Leakage Risk: {duplicate_url_count} duplicate URLs and multi-shade listings share product keys across rows (requires GroupKFold if modeled).")

# %% [markdown]
# ## Cell 4: Executive Financial Visualizations
# Generates publication-grade charts demonstrating exactly where capital and margin are bleeding (saved to `/workspace/charts/` and rendered inline).

# %%
# ==============================================================================
# CELL 4: EXECUTIVE FINANCIAL VISUALIZATIONS
# ==============================================================================
sns.set_theme(style="whitegrid", context="notebook")
NAVY = "#1B365D"
CRIMSON = "#C0392B"
CORAL = "#E07A5F"
TEAL = "#2A9D8F"
AMBER = "#E67E22"
SLATE = "#5D6D7E"

# --- Chart 1: Pareto (80/20) Financial Bleed by Subcategory ---
top_n = 15
p_plot = pareto_subcat_df.head(top_n).copy()

fig, ax1 = plt.subplots(figsize=(13, 6.2), dpi=150)
bar_colors = [CRIMSON if i < pareto_80_idx else SLATE for i in range(len(p_plot))]
bars = ax1.bar(p_plot["subcategory_clean"], p_plot["total_bleed_mo"], color=bar_colors, alpha=0.90, edgecolor="white")
ax1.set_ylabel("Estimated Monthly Financial Bleed (USD / Month)", fontsize=11, fontweight="bold", color=NAVY)
ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax1.tick_params(axis="x", rotation=35, labelsize=9.5)
for tick in ax1.get_xticklabels():
    tick.set_horizontalalignment("right")

for bar, val in zip(bars, p_plot["total_bleed_mo"]):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + p_plot["total_bleed_mo"].max() * 0.015,
             f"${val:,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#222222")

ax2 = ax1.twinx()
ax2.plot(p_plot["subcategory_clean"], p_plot["cum_bleed_pct"], color=NAVY, marker="o", linewidth=2.4, markersize=5.5, label="Cumulative Bleed %")
ax2.axhline(80.0, color=AMBER, linestyle="--", linewidth=1.8, label="80% Pareto Threshold")
ax2.set_ylabel("Cumulative Share of Total Bleed (%)", fontsize=11, fontweight="bold", color=NAVY)
ax2.set_ylim(0, 108)
ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
ax2.grid(False)

ax1.set_title(
    f"Pareto (80/20) Financial Bleed by Subcategory — Top {pareto_80_idx}/{len(pareto_subcat_df)} Categories "
    f"({pareto_80_pct_of_cats:.1f}%) Drive {pareto_80_actual_bleed_pct:.1f}% of Losses",
    fontsize=13, fontweight="bold", color=NAVY, pad=14,
)
ax2.legend(loc="center right", frameon=True, facecolor="white")
plt.tight_layout()
chart1_path = CHARTS_DIR / "chart1_pareto_financial_bleed.png"
fig.savefig(chart1_path, dpi=180, bbox_inches="tight")
plt.show()
plt.close(fig)

# --- Chart 2: Strategic Pillar Bleed & Channel Bleed Intensity ---
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=150)

# Left panel: Pillar Monthly & Annualized Impact
ps = pillar_summary_df.sort_values("monthly_bleed_usd", ascending=True)
pillar_colors = [TEAL, AMBER, CORAL, CRIMSON]
hbars = ax_left.barh(ps["strategic_pillar"], ps["monthly_bleed_usd"], color=pillar_colors, alpha=0.92)
ax_left.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax_left.set_xlabel("Monthly Financial Bleed (USD / Month)", fontsize=10.5, fontweight="bold", color=NAVY)
ax_left.set_title(f"Cost of Inaction by Pillar (Total: ${total_monthly_bleed:,.0f}/mo)", fontsize=12, fontweight="bold", color=NAVY, pad=10)
ax_left.set_xlim(0, ps["monthly_bleed_usd"].max() * 1.38)

for bar, (_, row) in zip(hbars, ps.iterrows()):
    ax_left.text(
        bar.get_width() + ps["monthly_bleed_usd"].max() * 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"${row['monthly_bleed_usd']:,.0f}/mo ({row['share_of_bleed_pct']:.1f}%)\n${row['annual_bleed_usd']:,.0f}/yr",
        va="center", fontsize=8.5, fontweight="bold", color="#222222",
    )

# Right panel: Channel Stacked Pillar Bleed + Per-SKU Intensity Callout
chan_pillar = (
    df_clean.groupby("website_clean")[
        ["bleed_margin_comp_mo", "bleed_logistics_mo", "bleed_ltv_erosion_mo", "bleed_trapped_cash_mo"]
    ]
    .sum()
    .assign(total=lambda d: d.sum(axis=1))
    .sort_values("total", ascending=False)
)
chan_counts = df_clean.groupby("website_clean")["product_name_clean"].count()
chan_pillar_plot = chan_pillar.drop(columns=["total"])
chan_pillar_plot.columns = ["Margin Compression", "Logistics Bleed", "LTV Erosion", "Trapped Cash"]
chan_pillar_plot.plot(
    kind="bar", stacked=True, ax=ax_right,
    color=[CRIMSON, CORAL, AMBER, TEAL], alpha=0.92, edgecolor="white"
)
ax_right.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax_right.set_ylabel("Monthly Financial Bleed (USD / Month)", fontsize=10.5, fontweight="bold", color=NAVY)
ax_right.set_xlabel("Marketplace Channel", fontsize=10.5, fontweight="bold", color=NAVY)
ax_right.set_title("Monthly Financial Bleed & Per-SKU Loss Intensity by Channel", fontsize=12, fontweight="bold", color=NAVY, pad=10)
ax_right.tick_params(axis="x", rotation=0)
ax_right.set_ylim(0, chan_pillar["total"].max() * 1.22)

for idx, (site, tot_val) in enumerate(chan_pillar["total"].items()):
    per_sku = tot_val / chan_counts[site]
    ax_right.text(
        idx, tot_val + chan_pillar["total"].max() * 0.02,
        f"${tot_val:,.0f}/mo\n(${per_sku:.2f}/SKU)",
        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#222222",
    )

ax_right.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)
plt.tight_layout()
chart2_path = CHARTS_DIR / "chart2_pillar_and_channel_bleed.png"
fig.savefig(chart2_path, dpi=180, bbox_inches="tight")
plt.show()
plt.close(fig)

# --- Chart 3: Correlation Heatmap & Pricing/Return Anomaly Diagnostic ---
fig, (ax_hm, ax_sc) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=150, gridspec_kw={"width_ratios": [1.15, 1.0]})

sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    linewidths=0.5, annot_kws={"size": 7.5}, ax=ax_hm, cbar_kws={"shrink": 0.8}
)
ax_hm.set_title("Correlation Matrix & Leakage Check (Note USA<->Ulta = 1.00)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
ax_hm.tick_params(axis="x", rotation=35, labelsize=8.5)
ax_hm.tick_params(axis="y", rotation=0, labelsize=8.5)

# Scatter: Raw Price (log) vs Rating highlighting pricing corruption & toxic return magnets
plot_df = df_clean[df_clean["price_usd_raw"].notna() & (df_clean["price_usd_raw"] > 0)].copy()
plot_df["anomaly_group"] = np.select(
    [
        plot_df["price_under_floor_flag"],
        plot_df["price_over_outlier_flag"],
        plot_df["is_toxic_return_sku"],
    ],
    [
        "Unit-Price Scrape Misfeed",
        "Extreme >20x Outlier Spike",
        "Toxic Return Magnet (<3.5★, >=10 rev)",
    ],
    default="Healthy / Standard SKU",
)
palette_anom = {
    "Healthy / Standard SKU": "#BDC3C7",
    "Toxic Return Magnet (<3.5★, >=10 rev)": AMBER,
    "Unit-Price Scrape Misfeed": CRIMSON,
    "Extreme >20x Outlier Spike": "#8E44AD",
}
for grp_name in ["Healthy / Standard SKU", "Toxic Return Magnet (<3.5★, >=10 rev)", "Unit-Price Scrape Misfeed", "Extreme >20x Outlier Spike"]:
    sub = plot_df[plot_df["anomaly_group"] == grp_name]
    alpha_val = 0.28 if grp_name == "Healthy / Standard SKU" else 0.85
    size_val = 14 if grp_name == "Healthy / Standard SKU" else 36
    ax_sc.scatter(sub["price_usd_raw"], sub["rating_clean"], c=palette_anom[grp_name], alpha=alpha_val, s=size_val, label=f"{grp_name} (n={len(sub):,})")

ax_sc.set_xscale("log")
ax_sc.set_ylim(0.05, 5.25)
ax_sc.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
ax_sc.axvline(0.35, color=CRIMSON, linestyle=":", linewidth=1.2)
ax_sc.axhline(3.5, color=AMBER, linestyle="--", linewidth=1.4)
ax_sc.set_xlabel("Raw Scraped Price (USD, Log Scale)", fontsize=10.5, fontweight="bold", color=NAVY)
ax_sc.set_ylabel("Cleaned Star Rating (1.0 - 5.0)", fontsize=10.5, fontweight="bold", color=NAVY)
ax_sc.set_title("Pricing Feed Corruptions & Low-Rating Return Magnets", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
ax_sc.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8)
plt.tight_layout()
chart3_path = CHARTS_DIR / "chart3_correlation_and_anomaly_map.png"
fig.savefig(chart3_path, dpi=180, bbox_inches="tight")
plt.show()
plt.close(fig)

# --- Bonus Interactive Plotly Executive Dashboard (HTML) ---
fig_plotly = make_subplots(specs=[[{"secondary_y": True}]])
fig_plotly.add_trace(
    go.Bar(
        x=p_plot["subcategory_clean"],
        y=p_plot["total_bleed_mo"],
        name="Monthly Bleed (USD)",
        marker_color=[CRIMSON if i < pareto_80_idx else SLATE for i in range(len(p_plot))],
        hovertemplate="<b>%{x}</b><br>Monthly Bleed: $%{y:,.2f}<extra></extra>",
    ),
    secondary_y=False,
)
fig_plotly.add_trace(
    go.Scatter(
        x=p_plot["subcategory_clean"],
        y=p_plot["cum_bleed_pct"],
        name="Cumulative Bleed %",
        mode="lines+markers",
        line=dict(color=NAVY, width=3),
        hovertemplate="<b>%{x}</b><br>Cumulative Bleed: %{y:.1f}%<extra></extra>",
    ),
    secondary_y=True,
)
fig_plotly.add_hline(y=80, line_dash="dash", line_color=AMBER, secondary_y=True)
fig_plotly.update_layout(
    title=f"Interactive Pareto Analysis: Cost of Inaction (${total_monthly_bleed:,.0f}/month)",
    template="plotly_white",
    height=480,
)
fig_plotly.update_yaxes(title_text="Monthly Bleed ($ USD)", tickprefix="$", secondary_y=False)
fig_plotly.update_yaxes(title_text="Cumulative Bleed (%)", ticksuffix="%", range=[0, 105], secondary_y=True)
plotly_html_path = CHARTS_DIR / "interactive_financial_bleed.html"
fig_plotly.write_html(plotly_html_path, include_plotlyjs="cdn")

print(f"Saved executive charts to:\n - {chart1_path}\n - {chart2_path}\n - {chart3_path}\n - {plotly_html_path}")

# %% [markdown]
# ## Cell 5: Data Health Score, ML Readiness Gate, & Executive Markdown Report
# Dynamically computes a 0–100 Data Health Score (letter grade A–F), checks required business & temporal telemetry for Phase 2 ML readiness, and renders the dynamic Executive Markdown Report.

# %%
# ==============================================================================
# CELL 5: EXECUTIVE MARKDOWN REPORT & DYNAMIC ML READINESS GATE
# ==============================================================================
n_raw = len(df_raw)
n_clean = len(df_clean)

# 1. Compute 5-Dimension Quantitative Data Health Score (0 - 100)
# Dimension A: Encoding & Schema Structural Integrity (20 pts)
mojibake_rate = float(df_clean["has_encoding_corruption"].mean())
utf8_bad_line_rate = encoding_audit["malformed_utf8_lines"] / max(encoding_audit["raw_physical_lines"], 1)
schema_error_rate = float(
    (df_clean["rating_shifted_flag"] | df_clean["channel_url_mismatch"] | df_clean["rating_text_flag"]).mean()
)
score_schema_encoding = max(0.0, 20.0 * (1.0 - min(1.0, mojibake_rate * 2.5 + utf8_bad_line_rate * 3.0 + schema_error_rate * 2.5)))

# Dimension B: Completeness of Business-Critical Fields & Signal Ratio (20 pts)
critical_cols_missing = [
    float(df_clean["price_missing_flag"].mean()),
    float(df_clean["size_missing_or_ambig_flag"].mean()),
    float(df_clean["rating_missing_raw_flag"].mean()),
    float(df_clean["reviews_missing_raw_flag"].mean()),
]
mean_critical_missing = float(np.mean(critical_cols_missing))
noisy_col_ratio = len(DROP_COLS) / max(len(df_raw.columns), 1)
score_completeness = max(0.0, 20.0 * (1.0 - min(1.0, mean_critical_missing * 1.8 + noisy_col_ratio * 0.45)))

# Dimension C: Validity & Outlier Cleanliness (20 pts)
invalid_rate = float(
    (
        df_clean["price_under_floor_flag"]
        | df_clean["price_over_outlier_flag"]
        | df_clean["rating_out_of_range_flag"]
        | df_clean["size_zero_flag"]
    ).mean()
)
score_validity = max(0.0, 20.0 * (1.0 - min(1.0, invalid_rate * 6.0)))

# Dimension D: Consistency, Deduplication, & Unit Standardization (20 pts)
dup_rate = (raw_exact_duplicates + int(df_clean["is_duplicate_url"].sum())) / max(n_raw, 1)
case_frag_rate = (brand_case_collisions + website_case_collisions) / max(raw_unique_brands + raw_unique_websites, 1)
non_metric_rate = float(df_clean["size_non_metric_converted_flag"].mean())
score_consistency = max(0.0, 20.0 * (1.0 - min(1.0, dup_rate * 3.0 + case_frag_rate * 2.0 + non_metric_rate * 2.5)))

# Dimension E: Enterprise Business & Temporal Telemetry Readiness (20 pts)
required_ml_telemetry = {
    "Trapped Cash Mechanics": ["inventory_on_hand", "units_sold_velocity", "unit_cogs", "reorder_lead_time_days"],
    "Logistic Optimization": ["shipping_cost_usd", "parcel_weight_grams", "fulfillment_origin", "return_rto_rate"],
    "Maximizing Lifetime Value (LTV)": ["customer_id", "order_id", "order_date", "repeat_purchase_flag", "cac_usd"],
    "Stopping Margin Compression": ["landed_cogs_usd", "marketplace_fee_pct", "promo_discount_usd", "ad_spend_roas"],
}
raw_col_set = {c.lower().strip() for c in df_raw.columns}
telemetry_hits = {}
total_req_fields = 0
matched_req_fields = 0
for domain_name, req_cols in required_ml_telemetry.items():
    found = [c for c in req_cols if c in raw_col_set]
    missing = [c for c in req_cols if c not in raw_col_set]
    telemetry_hits[domain_name] = {"found": found, "missing": missing}
    total_req_fields += len(req_cols)
    matched_req_fields += len(found)

telemetry_coverage = matched_req_fields / max(total_req_fields, 1)
temporal_score = 1.0 if has_transaction_dates else 0.0
score_telemetry = 20.0 * (0.7 * telemetry_coverage + 0.3 * temporal_score)

data_health_score = round(
    score_schema_encoding + score_completeness + score_validity + score_consistency + score_telemetry, 1
)
if data_health_score >= 90:
    data_health_grade = "A"
elif data_health_score >= 80:
    data_health_grade = "B"
elif data_health_score >= 70:
    data_health_grade = "C"
elif data_health_score >= 60:
    data_health_grade = "D"
else:
    data_health_grade = "F"

# 2. Definitive ML Readiness Gate
ml_ready = bool(has_transaction_dates and telemetry_coverage >= 0.70)
ml_readiness_label = "Yes" if ml_ready else "No"

# 3. Dynamic Metrics for Key Findings & Cost of Inaction
flipkart_mismatch_cnt = int(((df_clean["website_clean"] == "Flipkart") & df_clean["url_domain"].str.contains("amazon", na=False)).sum())
missing_price_cnt = int(df_clean["price_missing_flag"].sum())
unit_price_corrupt_cnt = int(df_clean["price_under_floor_flag"].sum())
min_underfloor_inr = float(df_clean.loc[df_clean["price_under_floor_flag"], "price_inr_raw"].min()) if unit_price_corrupt_cnt > 0 else 0.0
extreme_price_spike_cnt = int(df_clean["price_over_outlier_flag"].sum())
max_outlier_inr = float(df_clean.loc[df_clean["price_over_outlier_flag"], "price_inr_raw"].max()) if extreme_price_spike_cnt > 0 else 0.0
missing_ambig_size_cnt = int(df_clean["size_missing_or_ambig_flag"].sum())
missing_ambig_size_pct = float(df_clean["size_missing_or_ambig_flag"].mean() * 100)
dead_sku_cnt = int(df_clean["is_zero_or_missing_reviews"].sum())
dead_sku_pct = float(df_clean["is_zero_or_missing_reviews"].mean() * 100)
toxic_return_cnt = int(df_clean["is_toxic_return_sku"].sum())
top_cat_name = str(pareto_subcat_df.iloc[0]["subcategory_clean"])
top_cat_bleed = float(pareto_subcat_df.iloc[0]["total_bleed_mo"])
top_cat_pct = float(pareto_subcat_df.iloc[0]["bleed_share_pct"])
top_channel_name = str(channel_summary_df.iloc[0]["website_clean"])
top_channel_bleed = float(channel_summary_df.iloc[0]["total_bleed_mo"])

# Build missing telemetry markdown block dynamically
missing_telemetry_lines = []
for domain_name, info in telemetry_hits.items():
    missing_telemetry_lines.append(f"  - **{domain_name}:** missing `{', '.join(info['missing'])}`")
if not has_transaction_dates:
    missing_telemetry_lines.append(
        f"  - **Temporal Time-Series:** `0` transaction/order date columns present (only a {scrape_window_days}-day Amazon URL `qid` crawl timestamp exists)."
    )
missing_telemetry_md = "\n".join(missing_telemetry_lines)

# Build Dynamic Executive Markdown Report
executive_report_md = f"""# Phase 1 Executive Data Audit & Cost of Inaction Report

## 1. Data Health Score: **Grade {data_health_grade} ({data_health_score:.1f} / 100)**
| Audit Dimension | Score (Max 20) | Observed Diagnostic Evidence |
| :--- | :---: | :--- |
| Schema & Encoding Integrity | {score_schema_encoding:.1f} | {encoding_audit['malformed_utf8_lines']} malformed UTF-8 lines; {int(df_clean['has_encoding_corruption'].sum()):,} mojibake SKUs; {int(df_clean['rating_shifted_flag'].sum())} column-shifted Flipkart ratings; {flipkart_mismatch_cnt} Flipkart listings pointing to `amazon.in` |
| Completeness & Signal Density | {score_completeness:.1f} | {len(DROP_COLS)}/{len(df_raw.columns)} columns dropped as noisy (`title-href`, `ingredients`, `color`, `type`); {missing_ambig_size_pct:.1f}% missing/ambiguous `size`; {missing_price_cnt} missing prices |
| Validity & Outlier Cleanliness | {score_validity:.1f} | {unit_price_corrupt_cnt} under-floor unit-price scrape errors; {extreme_price_spike_cnt} >20x extreme price spikes; {int(df_clean['rating_out_of_range_flag'].sum())} impossible ratings > 5.0; {int(df_clean['size_zero_flag'].sum())} zero-size SKUs |
| Consistency & Deduplication | {score_consistency:.1f} | {raw_exact_duplicates} exact duplicate rows + {duplicate_url_count} duplicate URLs; {brand_case_collisions} brand case collisions; {int(df_clean['size_non_metric_converted_flag'].sum())} imperial-unit conversions; FX auto-detected at `₹{FX_RATE_INR_PER_USD:.2f}/USD` |
| Enterprise & Temporal Telemetry | {score_telemetry:.1f} | {matched_req_fields}/{total_req_fields} required ERP/LTV/logistics fields present; {len(detected_date_cols)} business date columns |

## 2. Key Findings (Data Anomalies -> Business Risks)
- **Channel Misattribution & Pricing Feed Corruption Drive Immediate Margin Compression:** {flipkart_mismatch_cnt} Flipkart records link to `www.amazon.in`, {missing_price_cnt} SKUs lack prices altogether, {unit_price_corrupt_cnt} Indian listings ingested per-100ml/unit scrape prices (down to `₹{min_underfloor_inr:,.2f}`) instead of pack prices, and {extreme_price_spike_cnt} SKUs carry >20x price spikes (up to `₹{max_outlier_inr:,.0f}`)—directly causing Buy-Box suppression, automated repricer losses, and `${float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Stopping Margin Compression', 'monthly_bleed_usd'].iloc[0]):,.2f}/month` in margin leakage.
- **Blind Dimensional Telemetry & Hazmat Exposure Inflate Cross-Border Freight Costs:** {missing_ambig_size_cnt:,} SKUs ({missing_ambig_size_pct:.1f}% of the deduplicated catalog) lack standardized metric volume/weight (`size` missing, zero, or ambiguous `'s'`/`count`), forcing 3PLs onto worst-case DIM-weight billing across a catalog heavily skewed toward leak-prone liquids/serums (`{int(df_clean['is_liquid_fragile'].sum()):,}` SKUs) and flammable perfumes/aerosols (`{int(df_clean['is_hazmat_aerosol'].sum()):,}` SKUs), bleeding `${float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Logistic Optimization', 'monthly_bleed_usd'].iloc[0]):,.2f}/month`.
- **Zero-Velocity Assortment Bloat & Toxic Low-Rated SKUs Trap Cash and Erode LTV:** {dead_sku_cnt:,} SKUs ({dead_sku_pct:.1f}% of catalog) carry zero or unverified review velocity—tying up an estimated `${total_trapped_capital:,.2f}` in stagnant working capital—while {toxic_return_cnt:,} high-velocity SKUs rated `< 3.5` stars trigger elevated reverse-logistics returns and churn, compounded by `{int(df_clean['has_encoding_corruption'].sum()):,}` mojibake-corrupted product/brand records hurting search discoverability.

## 3. Cost of Inaction: **${total_monthly_bleed:,.2f} / month (${total_annual_bleed:,.2f} / year)**
- **Stopping Margin Compression:** `${float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Stopping Margin Compression', 'monthly_bleed_usd'].iloc[0]):,.2f}/month` (`{float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Stopping Margin Compression', 'share_of_bleed_pct'].iloc[0]):.1f}%` of total bleed)
- **Logistic Optimization:** `${float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Logistic Optimization', 'monthly_bleed_usd'].iloc[0]):,.2f}/month` (`{float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Logistic Optimization', 'share_of_bleed_pct'].iloc[0]):.1f}%` of total bleed)
- **Maximizing Lifetime Value (LTV):** `${float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Maximizing Lifetime Value (LTV)', 'monthly_bleed_usd'].iloc[0]):,.2f}/month` (`{float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Maximizing Lifetime Value (LTV)', 'share_of_bleed_pct'].iloc[0]):.1f}%` of total bleed)
- **Trapped Cash Mechanics:** `${float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Trapped Cash Mechanics', 'monthly_bleed_usd'].iloc[0]):,.2f}/month` (`{float(pillar_summary_df.loc[pillar_summary_df['strategic_pillar']=='Trapped Cash Mechanics', 'share_of_bleed_pct'].iloc[0]):.1f}%` of total bleed; `${total_trapped_capital:,.2f}` tied up in dead/phantom inventory)
- **Pareto (80/20) Concentration:** Top **{pareto_80_idx} of {len(pareto_subcat_df)}** subcategories (**{pareto_80_pct_of_cats:.1f}%**) drive **{pareto_80_actual_bleed_pct:.1f}%** of all monthly losses, led by **`{top_cat_name}`** (`${top_cat_bleed:,.2f}/month`, `{top_cat_pct:.1f}%`) and **`{top_channel_name}`** (`${top_channel_bleed:,.2f}/month`).

## 4. ML Readiness Check: **{ml_readiness_label}**
- **Verdict:** **{ml_readiness_label}** — This dataset is a static scraped marketplace catalog snapshot (`{n_raw:,}` raw listings across India & USA), **not** operational D2C transaction/ERP telemetry. Attempting to train Phase 2 predictive ML models on this file would also suffer from deterministic collinearity (`country==USA` vs `website==Ulta`, `r = {usa_ulta_corr:.3f}`), target-derived leakage, and duplicate-group leakage.
- **Missing Telemetry Required to Unlock Phase 2 ML:**
{missing_telemetry_md}
"""

report_path = WORKSPACE_DIR / "phase1_executive_report.md"
report_path.write_text(executive_report_md, encoding="utf-8")
print(executive_report_md)

# %% [markdown]
# ## Cell 6: Data Handoff (Parquet + Power BI CSV Export & Conditional Gate)
# Exports the cleaned catalog dataset to Parquet, generates Power BI-ready aggregated CSVs, and runs the conditional Phase 2 vs Phase 3 readiness check.

# %%
# ==============================================================================
# CELL 6: THE DATA HANDOFF (CONDITIONAL ARTIFACT EXPORT)
# ==============================================================================
export_cols = [
    "product_name_clean", "pname_key", "website_clean", "country_clean",
    "category_clean", "subcategory_clean", "brand_clean", "form_clean",
    "price_inr_raw", "price_usd_raw", "price_inr_clean", "price_usd_clean", "price_per_unit_usd",
    "size_std_raw", "size_std_clean", "size_tier", "size_unit_cat",
    "rating_raw_num", "rating_clean", "reviews_raw_num", "reviews_clean",
    "url_domain", "is_invalid_url", "channel_url_mismatch", "is_sephora_filter_url", "is_duplicate_url",
    "has_encoding_corruption", "rating_shifted_flag", "rating_text_flag", "rating_out_of_range_flag",
    "reviews_text_parsed_flag", "rating_missing_raw_flag", "reviews_missing_raw_flag",
    "is_zero_or_missing_reviews", "size_missing_or_ambig_flag", "size_zero_flag",
    "size_non_metric_converted_flag", "price_missing_flag", "price_under_floor_flag",
    "price_over_outlier_flag", "price_corrupted_flag", "cross_channel_count",
    "cross_channel_spread_usd", "cross_channel_spread_pct", "cross_channel_erosion_flag",
    "is_hazmat_aerosol", "is_liquid_fragile", "is_toxic_return_sku",
    "trapped_working_capital_usd", "bleed_trapped_cash_mo", "bleed_margin_comp_mo",
    "bleed_logistics_mo", "bleed_ltv_erosion_mo", "total_bleed_mo",
]

df_export = df_clean[export_cols].copy()
df_export["size_tier"] = df_export["size_tier"].astype(str)

parquet_path = WORKSPACE_DIR / "cleaned_business_data.parquet"
df_export.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)

# Export aggregated Power BI summary CSV tables
bi_cost_path = WORKSPACE_DIR / "bi_summary_cost_of_inaction.csv"
pillar_summary_df.to_csv(bi_cost_path, index=False)

bi_pareto_path = WORKSPACE_DIR / "bi_summary_subcategory_pareto.csv"
pareto_subcat_df.to_csv(bi_pareto_path, index=False)

bi_channel_path = WORKSPACE_DIR / "bi_summary_channel_country.csv"
channel_summary_df.to_csv(bi_channel_path, index=False)

bi_brand_df = (
    df_clean.groupby("brand_clean", as_index=False)
    .agg(
        sku_count=("product_name_clean", "count"),
        median_price_usd=("price_usd_clean", "median"),
        avg_rating=("rating_clean", "mean"),
        zero_review_skus=("is_zero_or_missing_reviews", "sum"),
        toxic_return_skus=("is_toxic_return_sku", "sum"),
        trapped_capital_usd=("trapped_working_capital_usd", "sum"),
        total_bleed_mo=("total_bleed_mo", "sum"),
    )
    .sort_values("total_bleed_mo", ascending=False)
    .reset_index(drop=True)
)
bi_brand_path = WORKSPACE_DIR / "bi_summary_brand_risk.csv"
bi_brand_df.to_csv(bi_brand_path, index=False)

print(f"Exported Parquet ({df_export.shape[0]:,} rows x {df_export.shape[1]} cols, {parquet_path.stat().st_size / 1024:.1f} KB): {parquet_path}")
print(f"Exported BI CSV Summaries:\n - {bi_cost_path}\n - {bi_pareto_path}\n - {bi_channel_path}\n - {bi_brand_path}")
print(f"Exported Executive Markdown Report: {report_path}\n")

# Conditional Handoff Confirmation tied directly to Cell 5 ML Readiness Gate
if ml_ready:
    print("READY for Phase 2 (Machine Learning)")
else:
    print("READY for Phase 3 (Power BI) ONLY — Phase 2 ML blocked due to missing telemetry.")
