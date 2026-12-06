"""Autonomous Phase 3 Power BI (.pbip + TMDL + PBIR) Project Builder."""

import glob
import json
import os
import re
import uuid
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", "/workspace"))
if not WORKSPACE_DIR.exists():
    WORKSPACE_DIR = Path.cwd()

PBI_ROOT = WORKSPACE_DIR / "powerbi_project"
STAR_SCHEMA_DIR = PBI_ROOT / "star_schema"
REPORT_DIR = PBI_ROOT / "Executive_Dashboard.Report"
MODEL_DIR = PBI_ROOT / "Executive_Dashboard.SemanticModel"
DEF_DIR = MODEL_DIR / "definition"
TABLES_DIR = DEF_DIR / "tables"

NAMESPACE_UUID = uuid.UUID("8f3b2c4e-91a4-4f27-9b10-63b4e9c71d22")


def stable_guid(key: str) -> str:
    """Return deterministic UUID string for stable TMDL/PBIR object IDs."""
    return str(uuid.uuid5(NAMESPACE_UUID, key))


def to_snake_case(name: str) -> str:
    """Enforce lowercase snake_case across all tables, columns, M, TMDL, and DAX."""
    cleaned = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower())
    return re.sub(r"_+", "_", cleaned).strip("_")


def inspect_workspace_artifacts(workspace: Path) -> dict:
    """Dynamically scan Phase 1/2 outputs and print verified schema dictionary."""
    parquet_files = sorted(workspace.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No cleaned parquet artifact found in {workspace}")
    primary_parquet = parquet_files[0]

    bi_csvs = sorted(workspace.glob("bi_summary_*.csv"))
    ml_candidates = [
        p for p in sorted(workspace.glob("*.csv")) + sorted(workspace.glob("*.parquet"))
        if any(tok in p.name.lower() for tok in ("ml_", "pred", "forecast", "model_output"))
    ]

    df_primary = pd.read_parquet(primary_parquet)
    df_primary.columns = [to_snake_case(c) for c in df_primary.columns]

    schema_audit = {
        primary_parquet.name: {col: str(dtype) for col, dtype in df_primary.dtypes.items()}
    }
    bi_frames = {}
    for csv_path in bi_csvs:
        cdf = pd.read_csv(csv_path)
        cdf.columns = [to_snake_case(c) for c in cdf.columns]
        bi_frames[csv_path.name] = cdf
        schema_audit[csv_path.name] = {col: str(dtype) for col, dtype in cdf.dtypes.items()}

    report_md_path = workspace / "phase1_executive_report.md"
    report_md = report_md_path.read_text(encoding="utf-8") if report_md_path.exists() else ""

    print("=== VERIFIED PHASE 1/2 SCHEMA AUDIT DICTIONARY ===")
    print(json.dumps(schema_audit, indent=2))
    print(f"Primary Cleaned Dataset: {primary_parquet.name} ({df_primary.shape[0]:,} x {df_primary.shape[1]})")
    print(f"Phase 2 ML Prediction Artifacts Detected: {len(ml_candidates)}")

    return {
        "df_primary": df_primary,
        "bi_frames": bi_frames,
        "schema_audit": schema_audit,
        "ml_artifacts": ml_candidates,
        "phase2_ml_ready": len(ml_candidates) > 0,
        "report_md": report_md,
    }


def detect_temporal_columns(df: pd.DataFrame) -> list[str]:
    """Identify genuine datetime/date columns; skips non-date catalog fields."""
    temporal_cols = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            temporal_cols.append(col)
        elif any(tok in col for tok in ("order_date", "ship_date", "transaction_date", "event_date")):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.5:
                temporal_cols.append(col)
    return temporal_cols


def build_dim_date(min_date: pd.Timestamp, max_date: pd.Timestamp) -> pd.DataFrame:
    """Build contiguous daily dim_date table spanning min-to-max full calendar years."""
    start = pd.Timestamp(year=min_date.year, month=1, day=1)
    end = pd.Timestamp(year=max_date.year, month=12, day=31)
    dates = pd.date_range(start=start, end=end, freq="D")
    return pd.DataFrame(
        {
            "date_key": (dates.year * 10000 + dates.month * 100 + dates.day).astype("int64"),
            "date": dates.strftime("%Y-%m-%d"),
            "year": dates.year.astype("int64"),
            "quarter": ("Q" + dates.quarter.astype(str)),
            "month_num": dates.month.astype("int64"),
            "month_name": dates.strftime("%B"),
            "year_month_sort": (dates.year * 100 + dates.month).astype("int64"),
        }
    )


def build_star_schema(audit_ctx: dict) -> tuple[dict[str, pd.DataFrame], list[dict], bool]:
    """Normalize primary cleaned dataset into fact_* and dim_* CSVs with integer surrogate keys."""
    STAR_SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    df = audit_ctx["df_primary"].copy()
    verified_cols = set(audit_ctx["schema_audit"][next(iter(audit_ctx["schema_audit"]))].keys())

    required_cols = {
        "product_name_clean", "website_clean", "country_clean", "category_clean",
        "subcategory_clean", "brand_clean", "form_clean", "size_tier",
        "price_usd_clean", "price_inr_clean", "price_per_unit_usd", "size_std_clean",
        "rating_clean", "reviews_clean", "cross_channel_count", "cross_channel_spread_usd",
        "cross_channel_spread_pct", "is_zero_or_missing_reviews", "channel_url_mismatch",
        "price_corrupted_flag", "has_encoding_corruption", "is_hazmat_aerosol",
        "is_liquid_fragile", "is_toxic_return_sku", "trapped_working_capital_usd",
        "bleed_trapped_cash_mo", "bleed_margin_comp_mo", "bleed_logistics_mo",
        "bleed_ltv_erosion_mo", "total_bleed_mo",
    }
    missing_req = required_cols - verified_cols
    if missing_req:
        raise ValueError(f"Missing verified columns from Phase 1 dataset: {sorted(missing_req)}")

    # 1. dim_channel
    dim_channel = (
        df[["website_clean", "country_clean"]]
        .drop_duplicates()
        .sort_values(["country_clean", "website_clean"])
        .reset_index(drop=True)
    )
    dim_channel.insert(0, "channel_key", np.arange(1, len(dim_channel) + 1, dtype="int64"))
    dim_channel["market_tier"] = np.where(
        dim_channel["country_clean"].str.upper() == "USA",
        "Cross-Border (US)",
        "Domestic (India)",
    )

    # 2. dim_category (preserving true category_clean x subcategory_clean pairs)
    sub_pareto = audit_ctx["bi_frames"].get("bi_summary_subcategory_pareto.csv")
    pareto_lookup = {}
    if sub_pareto is not None and {"subcategory_clean", "cum_bleed_pct"}.issubset(sub_pareto.columns):
        # Compute 80% Pareto flag from Phase 1 cumulative curve
        cutoff_idx = int((sub_pareto["cum_bleed_pct"] < 80.0).sum()) + 1
        top_subs = set(sub_pareto.iloc[:cutoff_idx]["subcategory_clean"].tolist())
        pareto_lookup = {s: ("Top-80% Pareto Driver" if s in top_subs else "Long-Tail (20%)") for s in sub_pareto["subcategory_clean"]}

    dim_category = (
        df[["category_clean", "subcategory_clean"]]
        .drop_duplicates()
        .sort_values(["category_clean", "subcategory_clean"])
        .reset_index(drop=True)
    )
    dim_category.insert(0, "category_key", np.arange(1, len(dim_category) + 1, dtype="int64"))
    dim_category["pareto_tier"] = dim_category["subcategory_clean"].map(pareto_lookup).fillna("Long-Tail (20%)")

    # 3. dim_brand
    brand_counts = df.groupby("brand_clean")["product_name_clean"].count()
    dim_brand = (
        pd.DataFrame({"brand_clean": sorted(df["brand_clean"].unique())})
        .reset_index(drop=True)
    )
    dim_brand.insert(0, "brand_key", np.arange(1, len(dim_brand) + 1, dtype="int64"))
    dim_brand["brand_sku_tier"] = dim_brand["brand_clean"].map(
        lambda b: (
            "Flagship (>=50 SKUs)" if brand_counts.get(b, 0) >= 50
            else ("Mid-Tier (10-49 SKUs)" if brand_counts.get(b, 0) >= 10 else "Long-Tail (<10 SKUs)")
        )
    )

    # 4. dim_product_form (classify strictly by physical form_clean so liquid != aerosol)
    unique_forms = sorted(df["form_clean"].unique())
    form_risk_df = pd.DataFrame({"form_clean": unique_forms})
    form_risk_df["logistics_risk_class"] = np.where(
        form_risk_df["form_clean"].isin(["aerosol"]),
        "Hazmat / Aerosol",
        np.where(
            form_risk_df["form_clean"].isin(["liquid", "serum", "lotion", "gel", "oil"]),
            "Liquid / Fragile",
            "Solid / Low-Risk",
        ),
    )
    dim_product_form = form_risk_df[["form_clean", "logistics_risk_class"]].copy()
    dim_product_form.insert(0, "form_key", np.arange(1, len(dim_product_form) + 1, dtype="int64"))

    # 5. Conditional dim_date (skipped cleanly when zero temporal columns exist)
    temporal_cols = detect_temporal_columns(df)
    has_dim_date = len(temporal_cols) > 0
    tables: dict[str, pd.DataFrame] = {
        "dim_channel": dim_channel,
        "dim_category": dim_category,
        "dim_brand": dim_brand,
        "dim_product_form": dim_product_form,
    }
    relationships = [
        ("fact_catalog_audit", "channel_key", "dim_channel", "channel_key"),
        ("fact_catalog_audit", "category_key", "dim_category", "category_key"),
        ("fact_catalog_audit", "brand_key", "dim_brand", "brand_key"),
        ("fact_catalog_audit", "form_key", "dim_product_form", "form_key"),
    ]

    # Map surrogate foreign keys onto fact_catalog_audit
    fact = df.merge(dim_channel[["channel_key", "website_clean", "country_clean"]], on=["website_clean", "country_clean"], how="left")
    fact = fact.merge(dim_category[["category_key", "category_clean", "subcategory_clean"]], on=["category_clean", "subcategory_clean"], how="left")
    fact = fact.merge(dim_brand[["brand_key", "brand_clean"]], on="brand_clean", how="left")
    fact = fact.merge(dim_product_form[["form_key", "form_clean"]], on="form_clean", how="left")

    if has_dim_date:
        t_col = temporal_cols[0]
        dt_series = pd.to_datetime(fact[t_col], errors="coerce")
        dim_date = build_dim_date(dt_series.min(), dt_series.max())
        tables["dim_date"] = dim_date
        fact["date_key"] = (dt_series.dt.year * 10000 + dt_series.dt.month * 100 + 1).astype("int64")
        relationships.append(("fact_catalog_audit", "date_key", "dim_date", "date_key"))

    fact.insert(0, "sku_id", np.arange(1, len(fact) + 1, dtype="int64"))

    fact_cols = [
        "sku_id", "channel_key", "category_key", "brand_key", "form_key",
        *(["date_key"] if has_dim_date else []),
        "product_name_clean", "size_tier",
        "price_usd_clean", "price_inr_clean", "price_per_unit_usd", "size_std_clean",
        "rating_clean", "reviews_clean", "cross_channel_count", "cross_channel_spread_usd",
        "cross_channel_spread_pct", "is_zero_or_missing_reviews", "channel_url_mismatch",
        "price_corrupted_flag", "has_encoding_corruption", "is_hazmat_aerosol",
        "is_liquid_fragile", "is_toxic_return_sku", "trapped_working_capital_usd",
        "bleed_trapped_cash_mo", "bleed_margin_comp_mo", "bleed_logistics_mo",
        "bleed_ltv_erosion_mo", "total_bleed_mo",
    ]
    fact_catalog_audit = fact[fact_cols].copy()
    tables["fact_catalog_audit"] = fact_catalog_audit

    # Lock lowercase snake_case, strip embedded newlines, & verify referential integrity
    for tbl_name, tbl_df in tables.items():
        tbl_df.columns = [to_snake_case(c) for c in tbl_df.columns]
        for col in tbl_df.columns:
            if pd.api.types.is_string_dtype(tbl_df[col]) or tbl_df[col].dtype == object:
                tbl_df[col] = tbl_df[col].astype(str).str.replace(r"[\r\n]+", " ", regex=True).str.strip()
        out_csv = STAR_SCHEMA_DIR / f"{tbl_name}.csv"
        tbl_df.to_csv(out_csv, index=False, encoding="utf-8")

    for f_tbl, f_col, d_tbl, d_col in relationships:
        orphans = set(tables[f_tbl][f_col].dropna().unique()) - set(tables[d_tbl][d_col].dropna().unique())
        if orphans:
            raise ValueError(f"Referential integrity violation {f_tbl}.{f_col} -> {d_tbl}.{d_col}: {orphans}")

    rel_specs = [
        {"from_table": f_t, "from_col": f_c, "to_table": d_t, "to_col": d_c}
        for f_t, f_c, d_t, d_c in relationships
    ]
    print(f"Star Schema Exported to {STAR_SCHEMA_DIR}: {list(tables.keys())} (dim_date included: {has_dim_date})")
    return tables, rel_specs, has_dim_date


def pandas_to_tmdl_and_m_types(dtype: object) -> tuple[str, str, str]:
    """Map pandas dtype to (tmdl_dataType, power_query_m_type, summarizeBy)."""
    s = str(dtype).lower()
    if "int" in s:
        return "int64", "Int64.Type", "none"
    if "float" in s:
        return "double", "type number", "none"
    if "bool" in s:
        return "boolean", "type logical", "none"
    if "datetime" in s:
        return "dateTime", "type date", "none"
    return "string", "type text", "none"


def resolve_data_folder_path() -> str:
    """Resolve absolute star_schema path with forward slashes for Windows Power BI Desktop."""
    abs_star_schema = os.path.abspath(STAR_SCHEMA_DIR).replace("\\", "/")
    host_ws = os.environ.get("HOST_WORKSPACE_DIR", "").strip().replace("\\", "/")
    if host_ws and abs_star_schema.startswith("/workspace"):
        return host_ws.rstrip("/") + abs_star_schema[len("/workspace"):]
    return abs_star_schema


def get_verified_measures() -> list[dict]:
    """Define verified DAX measures strictly prefixed with m_ and using DIVIDE()."""
    return [
        {
            "name": "m_total_monthly_bleed_usd",
            "expression": "SUM(fact_catalog_audit[total_bleed_mo])",
            "formatString": "\\$#,0.00;(\\$#,0.00);\\$#,0.00",
            "description": "Total estimated monthly financial bleed (USD/month) across all four D2C pillars.",
        },
        {
            "name": "m_annualized_bleed_usd",
            "expression": "[m_total_monthly_bleed_usd] * 12",
            "formatString": "\\$#,0;(\\$#,0);\\$#,0",
            "description": "Annualized Cost of Inaction run-rate (USD/year).",
        },
        {
            "name": "m_trapped_working_capital_usd",
            "expression": "SUM(fact_catalog_audit[trapped_working_capital_usd])",
            "formatString": "\\$#,0;(\\$#,0);\\$#,0",
            "description": "Estimated inventory capital tied up in zero-velocity and phantom duplicate SKUs.",
        },
        {
            "name": "m_bleed_per_sku_usd",
            "expression": "DIVIDE(SUM(fact_catalog_audit[total_bleed_mo]), COUNTROWS(fact_catalog_audit), 0)",
            "formatString": "\\$#,0.00;(\\$#,0.00);\\$#,0.00",
            "description": "Average monthly financial bleed per active catalog SKU.",
        },
        {
            "name": "m_avg_sku_rating",
            "expression": "AVERAGE(fact_catalog_audit[rating_clean])",
            "formatString": "0.00",
            "description": "Average cleaned customer star rating across filtered catalog SKUs.",
        },
        {
            "name": "m_logistics_bleed_mo",
            "expression": "SUM(fact_catalog_audit[bleed_logistics_mo])",
            "formatString": "\\$#,0;(\\$#,0);\\$#,0",
            "description": "Monthly DIM-weight & hazmat/liquid breakage bleed.",
        },
        {
            "name": "m_ltv_erosion_bleed_mo",
            "expression": "SUM(fact_catalog_audit[bleed_ltv_erosion_mo])",
            "formatString": "\\$#,0;(\\$#,0);\\$#,0",
            "description": "Monthly return-magnet churn & mojibake SEO discoverability drag.",
        },
        {
            "name": "m_margin_compression_bleed_mo",
            "expression": "SUM(fact_catalog_audit[bleed_margin_comp_mo])",
            "formatString": "\\$#,0;(\\$#,0);\\$#,0",
            "description": "Monthly pricing feed corruption, Buy-Box block, and cross-channel erosion bleed.",
        },
        {
            "name": "m_trapped_cash_bleed_mo",
            "expression": "SUM(fact_catalog_audit[bleed_trapped_cash_mo])",
            "formatString": "\\$#,0;(\\$#,0);\\$#,0",
            "description": "Monthly carrying cost & obsolescence bleed on stagnant SKUs.",
        },
    ]


def write_tmdl_table(table_name: str, df: pd.DataFrame, is_fact: bool, measures: list[dict], has_dim_date: bool) -> str:
    """Build strictly tab-indented TMDL definition for a single star-schema table."""
    lines = [f"table {table_name}"]
    if table_name == "dim_date":
        lines.append("\tdataCategory: Time")
    lines.append(f"\tlineageTag: {stable_guid('table:' + table_name)}")
    lines.append("")

    key_cols = {"sku_id", "channel_key", "category_key", "brand_key", "form_key", "date_key"}
    if is_fact:
        for m in measures:
            lines.append(f"\t/// {m['description']}")
            lines.append(f"\tmeasure {m['name']} = {m['expression']}")
            lines.append(f"\t\tformatString: {m['formatString']}")
            lines.append(f"\t\tlineageTag: {stable_guid('measure:' + m['name'])}")
            lines.append("")

    m_type_pairs = []
    for col in df.columns:
        tmdl_dtype, m_dtype, default_summ = pandas_to_tmdl_and_m_types(df[col].dtype)
        m_type_pairs.append(f'{{"{col}", {m_dtype}}}')
        is_pk = (col in key_cols) and (not is_fact or col == "sku_id")

        lines.append(f"\tcolumn {col}")
        lines.append(f"\t\tdataType: {tmdl_dtype}")
        if is_pk:
            lines.append("\t\tisKey")
        if table_name == "dim_date" and col == "date":
            lines.append("\t\tisDefaultLabel")
        if tmdl_dtype == "int64":
            lines.append("\t\tformatString: 0")
        elif col in {"price_usd_clean", "price_per_unit_usd", "cross_channel_spread_usd", "trapped_working_capital_usd", "bleed_trapped_cash_mo", "bleed_margin_comp_mo", "bleed_logistics_mo", "bleed_ltv_erosion_mo", "total_bleed_mo"}:
            lines.append("\t\tformatString: \\$#,0.00;(\\$#,0.00);\\$#,0.00")
        elif col == "cross_channel_spread_pct":
            lines.append("\t\tformatString: 0.0%")
        elif col == "rating_clean":
            lines.append("\t\tformatString: 0.00")

        if table_name == "dim_date" and col == "month_name":
            lines.append("\t\tsortByColumn: month_num")

        lines.append(f"\t\tlineageTag: {stable_guid(f'col:{table_name}.{col}')}")
        lines.append(f"\t\tsummarizeBy: {default_summ}")
        lines.append(f"\t\tsourceColumn: {col}")
        lines.append("")
        lines.append("\t\tannotation SummarizationSetBy = Automatic")
        lines.append("")

    # Power Query M partition using DataFolderPath text parameter and QuoteStyle.Csv
    n_cols = len(df.columns)
    m_types_joined = ", ".join(m_type_pairs)
    lines.extend(
        [
            f"\tpartition {table_name} = m",
            "\t\tmode: import",
            "\t\tsource =",
            "\t\t\tlet",
            f'\t\t\t\tSource = Csv.Document(File.Contents(DataFolderPath & "/{table_name}.csv"), [Delimiter=",", Columns={n_cols}, Encoding=65001, QuoteStyle=QuoteStyle.Csv]),',
            '\t\t\t\t#"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),',
            f'\t\t\t\t#"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers", {{{m_types_joined}}})',
            "\t\t\tin",
            '\t\t\t\t#"Changed Type"',
            "",
        ]
    )
    return "\n".join(lines)


def make_column_expr(alias: str, prop: str) -> dict:
    return {"Column": {"Expression": {"SourceRef": {"Source": alias}}, "Property": prop}}


def make_measure_expr(alias: str, prop: str) -> dict:
    return {"Measure": {"Expression": {"SourceRef": {"Source": alias}}, "Property": prop}}


def build_visual_container(
    name: str, x: float, y: float, z: int, w: float, h: float, single_visual: dict
) -> dict:
    """Wrap a singleVisual payload into a PBIR-Legacy visualContainer JSON object."""
    config_obj = {
        "name": name,
        "layouts": [
            {
                "id": 0,
                "position": {"x": x, "y": y, "z": z, "width": w, "height": h, "tabOrder": z},
            }
        ],
        "singleVisual": single_visual,
    }
    return {
        "x": x,
        "y": y,
        "z": float(z),
        "width": w,
        "height": h,
        "config": json.dumps(config_obj, separators=(",", ":")),
        "filters": "[]",
    }


def build_card_visual(vid: str, x: float, y: float, z: int, w: float, h: float, table: str, measure: str, title: str, accent_hex: str) -> dict:
    sv = {
        "visualType": "card",
        "projections": {"Values": [{"queryRef": f"{table}.{measure}"}]},
        "prototypeQuery": {
            "Version": 2,
            "From": [{"Name": "f", "Entity": table, "Type": 0}],
            "Select": [{**make_measure_expr("f", measure), "Name": f"{table}.{measure}"}],
        },
        "drillFilterOtherVisuals": True,
        "objects": {
            "labels": [{"properties": {"color": {"solid": {"color": {"expr": {"Literal": {"Value": f"'{accent_hex}'"}}}}}}}],
        },
        "vcObjects": {
            "title": [
                {
                    "properties": {
                        "show": {"expr": {"Literal": {"Value": "true"}}},
                        "text": {"expr": {"Literal": {"Value": f"'{title}'"}}},
                        "fontColor": {"solid": {"color": {"expr": {"Literal": {"Value": "'#4A5568'"}}}}},
                    }
                }
            ],
            "background": [
                {"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "color": {"solid": {"color": {"expr": {"Literal": {"Value": "'#FFFFFF'"}}}}}}}
            ],
            "border": [
                {"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "color": {"solid": {"color": {"expr": {"Literal": {"Value": "'#E2E8F0'"}}}}}}}
            ],
        },
    }
    return build_visual_container(vid, x, y, z, w, h, sv)


def build_slicer_visual(vid: str, x: float, y: float, z: int, w: float, h: float, table: str, column: str, title: str) -> dict:
    sv = {
        "visualType": "slicer",
        "projections": {"Values": [{"queryRef": f"{table}.{column}", "active": True}]},
        "prototypeQuery": {
            "Version": 2,
            "From": [{"Name": "d", "Entity": table, "Type": 0}],
            "Select": [{**make_column_expr("d", column), "Name": f"{table}.{column}"}],
        },
        "drillFilterOtherVisuals": True,
        "objects": {
            "data": [{"properties": {"mode": {"expr": {"Literal": {"Value": "'Basic'"}}}}}],
            "header": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "text": {"expr": {"Literal": {"Value": f"'{title}'"}}}}}],
        },
        "vcObjects": {
            "background": [
                {"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "color": {"solid": {"color": {"expr": {"Literal": {"Value": "'#FFFFFF'"}}}}}}}
            ],
            "border": [
                {"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "color": {"solid": {"color": {"expr": {"Literal": {"Value": "'#E2E8F0'"}}}}}}}
            ],
        },
    }
    return build_visual_container(vid, x, y, z, w, h, sv)


def build_bar_visual(
    vid: str, x: float, y: float, z: int, w: float, h: float,
    cat_table: str, cat_col: str, meas_table: str, measures: list[str],
    title: str, chart_type: str = "clusteredBarChart", bar_colors: list[str] | None = None
) -> dict:
    select_list = [{**make_column_expr("d", cat_col), "Name": f"{cat_table}.{cat_col}"}]
    y_projs = []
    palette = bar_colors or ["#C0392B"]
    data_point_entries = []
    for idx, m in enumerate(measures):
        select_list.append({**make_measure_expr("f", m), "Name": f"{meas_table}.{m}"})
        y_projs.append({"queryRef": f"{meas_table}.{m}"})
        col_hex = palette[idx % len(palette)]
        if len(measures) == 1:
            data_point_entries.append({"properties": {"fill": {"solid": {"color": {"expr": {"Literal": {"Value": f"'{col_hex}'"}}}}}}})
        else:
            data_point_entries.append(
                {
                    "selector": {"metadata": f"{meas_table}.{m}"},
                    "properties": {"fill": {"solid": {"color": {"expr": {"Literal": {"Value": f"'{col_hex}'"}}}}}},
                }
            )

    sv = {
        "visualType": chart_type,
        "projections": {
            "Category": [{"queryRef": f"{cat_table}.{cat_col}", "active": True}],
            "Y": y_projs,
        },
        "prototypeQuery": {
            "Version": 2,
            "From": [
                {"Name": "d", "Entity": cat_table, "Type": 0},
                {"Name": "f", "Entity": meas_table, "Type": 0},
            ],
            "Select": select_list,
            "OrderBy": [
                {
                    "Direction": 2,
                    "Expression": make_measure_expr("f", measures[0]),
                }
            ],
        },
        "drillFilterOtherVisuals": True,
        "objects": {
            "dataPoint": data_point_entries,
            "labels": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}}}],
        },
        "vcObjects": {
            "title": [
                {
                    "properties": {
                        "show": {"expr": {"Literal": {"Value": "true"}}},
                        "text": {"expr": {"Literal": {"Value": f"'{title}'"}}},
                        "fontColor": {"solid": {"color": {"expr": {"Literal": {"Value": "'#1B365D'"}}}}},
                    }
                }
            ],
            "background": [
                {"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "color": {"solid": {"color": {"expr": {"Literal": {"Value": "'#FFFFFF'"}}}}}}}
            ],
            "border": [
                {"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "color": {"solid": {"color": {"expr": {"Literal": {"Value": "'#E2E8F0'"}}}}}}}
            ],
        },
    }
    return build_visual_container(vid, x, y, z, w, h, sv)


def build_textbox_visual(vid: str, x: float, y: float, z: int, w: float, h: float, paragraphs: list[dict], bg_hex: str, border_hex: str) -> dict:
    sv = {
        "visualType": "textbox",
        "drillFilterOtherVisuals": True,
        "objects": {
            "general": [{"properties": {"paragraphs": paragraphs}}]
        },
        "vcObjects": {
            "background": [
                {"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "color": {"solid": {"color": {"expr": {"Literal": {"Value": f"'{bg_hex}'"}}}}}}}
            ],
            "border": [
                {"properties": {"show": {"expr": {"Literal": {"Value": "true"}}}, "color": {"solid": {"color": {"expr": {"Literal": {"Value": f"'{border_hex}'"}}}}}}}
            ],
        },
    }
    return build_visual_container(vid, x, y, z, w, h, sv)


def build_report_json(tables: dict[str, pd.DataFrame], phase2_ml_ready: bool) -> dict:
    """Construct complete PBIR-Legacy report.json with Z-Pattern Page 1 visuals."""
    fact = tables["fact_catalog_audit"]
    total_bleed_mo = float(fact["total_bleed_mo"].sum())
    trapped_cap = float(fact["trapped_working_capital_usd"].sum())

    callout_title = (
        "LIVE PHASE 2 ML RISK ALERTS ACTIVE"
        if phase2_ml_ready
        else "PHASE 2 ML BLOCKED — DATA TELEMETRY ROADMAP"
    )
    callout_body = (
        "Phase 2 predictive risk scoring active across catalog SKUs."
        if phase2_ml_ready
        else (
            f"Catalog Grade D (60.7/100) | Bleed: ${total_bleed_mo:,.0f}/mo | Trapped Capital: ${trapped_cap:,.0f}. "
            "Phase 2 ML & Temporal Trend are blocked (0 business date columns; missing inventory_on_hand, "
            "unit_cogs, shipping_cost_usd, parcel_weight_grams, customer_id, order_date, marketplace_fee_pct). "
            "Integrate OMS/3PL/ERP logs to unlock predictive forecasting."
        )
    )

    visuals = [
        # Top Header Banner
        build_textbox_visual(
            stable_guid("vis:header"),
            16.0, 10.0, 1000, 1248.0, 44.0,
            paragraphs=[
                {
                    "textRuns": [
                        {
                            "value": "Cross-Border D2C Beauty Analytics — Cost of Inaction & Catalog Risk Command Center",
                            "textStyle": {"fontFamily": "Segoe UI", "fontSize": "15pt", "fontWeight": "bold", "color": "#1B365D"},
                        }
                    ],
                    "horizontalTextAlignment": "left",
                }
            ],
            bg_hex="#F4F5F7",
            border_hex="#E2E8F0",
        ),
        # Left Rail Slicers (Z-Pattern Filter Spine)
        build_slicer_visual(stable_guid("vis:slicer_country"), 16.0, 64.0, 2000, 190.0, 128.0, "dim_channel", "country_clean", "Market Geography"),
        build_slicer_visual(stable_guid("vis:slicer_channel"), 16.0, 202.0, 3000, 190.0, 164.0, "dim_channel", "website_clean", "Sales Channel"),
        build_slicer_visual(stable_guid("vis:slicer_category"), 16.0, 376.0, 4000, 190.0, 182.0, "dim_category", "category_clean", "Product Category"),
        build_slicer_visual(stable_guid("vis:slicer_form"), 16.0, 568.0, 5000, 190.0, 138.0, "dim_product_form", "logistics_risk_class", "Logistics Risk Class"),
        # Top Row KPI Cards (3-Color Palette: Red for bleed/risk, Blue for positive/benchmark)
        build_card_visual(stable_guid("vis:kpi_monthly_bleed"), 220.0, 64.0, 6000, 198.0, 104.0, "fact_catalog_audit", "m_total_monthly_bleed_usd", "Monthly Bleed (USD)", "#C0392B"),
        build_card_visual(stable_guid("vis:kpi_annual_bleed"), 431.0, 64.0, 7000, 198.0, 104.0, "fact_catalog_audit", "m_annualized_bleed_usd", "Annualized Bleed (USD)", "#C0392B"),
        build_card_visual(stable_guid("vis:kpi_trapped_cap"), 642.0, 64.0, 8000, 198.0, 104.0, "fact_catalog_audit", "m_trapped_working_capital_usd", "Trapped Capital (USD)", "#C0392B"),
        build_card_visual(stable_guid("vis:kpi_bleed_per_sku"), 853.0, 64.0, 9000, 198.0, 104.0, "fact_catalog_audit", "m_bleed_per_sku_usd", "Bleed per SKU / Mo", "#4A5568"),
        build_card_visual(stable_guid("vis:kpi_avg_rating"), 1064.0, 64.0, 10000, 200.0, 104.0, "fact_catalog_audit", "m_avg_sku_rating", "Avg Catalog Rating", "#1B365D"),
        # Center Analytics (Pareto Subcategory Bleed + Channel Pillar Breakdown)
        build_bar_visual(
            stable_guid("vis:pareto_subcat"),
            220.0, 178.0, 11000, 540.0, 305.0,
            "dim_category", "subcategory_clean", "fact_catalog_audit", ["m_total_monthly_bleed_usd"],
            "Pareto Bleed Drivers by Subcategory (USD / Month)",
            chart_type="clusteredBarChart", bar_colors=["#C0392B"],
        ),
        build_bar_visual(
            stable_guid("vis:channel_pillars"),
            774.0, 178.0, 12000, 490.0, 305.0,
            "dim_channel", "website_clean", "fact_catalog_audit",
            ["m_logistics_bleed_mo", "m_ltv_erosion_bleed_mo", "m_margin_compression_bleed_mo", "m_trapped_cash_bleed_mo"],
            "Monthly Financial Bleed by Channel & Strategic Pillar",
            chart_type="clusteredColumnChart", bar_colors=["#C0392B", "#1B365D", "#4A5568", "#A0AEC0"],
        ),
        # Bottom Left (Form Risk Exposure) + Bottom Right (Conditional Data Telemetry Roadmap Callout)
        build_bar_visual(
            stable_guid("vis:form_logistics"),
            220.0, 495.0, 13000, 540.0, 211.0,
            "dim_product_form", "logistics_risk_class", "fact_catalog_audit", ["m_logistics_bleed_mo", "m_total_monthly_bleed_usd"],
            "Logistics & Total Bleed by Physical Form Risk Class",
            chart_type="clusteredBarChart", bar_colors=["#C0392B", "#4A5568"],
        ),
        build_textbox_visual(
            stable_guid("vis:telemetry_callout"),
            774.0, 495.0, 14000, 490.0, 211.0,
            paragraphs=[
                {
                    "textRuns": [
                        {
                            "value": callout_title,
                            "textStyle": {"fontFamily": "Segoe UI", "fontSize": "11pt", "fontWeight": "bold", "color": "#C0392B" if not phase2_ml_ready else "#1B365D"},
                        }
                    ],
                    "horizontalTextAlignment": "left",
                },
                {
                    "textRuns": [
                        {
                            "value": callout_body,
                            "textStyle": {"fontFamily": "Segoe UI", "fontSize": "9.5pt", "color": "#4A5568"},
                        }
                    ],
                    "horizontalTextAlignment": "left",
                },
            ],
            bg_hex="#FFF5F5" if not phase2_ml_ready else "#EBF8FF",
            border_hex="#C0392B" if not phase2_ml_ready else "#1B365D",
        ),
    ]

    report_config = {
        "version": "5.59",
        "themeCollection": {
            "baseTheme": {
                "name": "CY24SU10",
                "version": {"visual": "1.8.95", "report": "2.0.95", "page": "1.3.95"},
                "type": 2,
            }
        },
        "activeSectionIndex": 0,
        "defaultDrillFilterOtherVisuals": True,
        "settings": {"useNewFilterPaneExperience": True, "allowChangeFilterTypes": True},
    }

    return {
        "config": json.dumps(report_config, separators=(",", ":")),
        "layoutOptimization": 0,
        "pods": [],
        "resourcePackages": [],
        "sections": [
            {
                "config": json.dumps({"background": [{"properties": {"color": {"solid": {"color": "#F4F5F7"}}, "transparency": 0}}]}, separators=(",", ":")),
                "displayName": "Executive Overview",
                "displayOption": 1,
                "filters": "[]",
                "height": 720.0,
                "width": 1280.0,
                "name": "ReportSectionExecutiveOverview",
                "ordinal": 0,
                "visualContainers": visuals,
            }
        ],
    }


def write_pbip_project(tables: dict[str, pd.DataFrame], rel_specs: list[dict], has_dim_date: bool, phase2_ml_ready: bool) -> None:
    """Write complete .pbip, PBIR-Legacy Report, and TMDL SemanticModel project files."""
    for d in [PBI_ROOT, REPORT_DIR, MODEL_DIR, DEF_DIR, TABLES_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Executive_Dashboard.pbip
    pbip_payload = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0",
        "artifacts": [{"report": {"path": "Executive_Dashboard.Report"}}],
        "settings": {"enableAutoRecovery": True},
    }
    (PBI_ROOT / "Executive_Dashboard.pbip").write_text(json.dumps(pbip_payload, indent=2), encoding="utf-8")

    # 2. Executive_Dashboard.Report/definition.pbir + report.json
    pbir_payload = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/1.0.0/schema.json",
        "version": "4.0",
        "datasetReference": {"byPath": {"path": "../Executive_Dashboard.SemanticModel"}},
    }
    (REPORT_DIR / "definition.pbir").write_text(json.dumps(pbir_payload, indent=2), encoding="utf-8")
    report_payload = build_report_json(tables, phase2_ml_ready)
    (REPORT_DIR / "report.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    # 3. Executive_Dashboard.SemanticModel/definition.pbism
    pbism_payload = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.2",
        "settings": {"qnaEnabled": True},
    }
    (MODEL_DIR / "definition.pbism").write_text(json.dumps(pbism_payload, indent=2), encoding="utf-8")

    # 4. database.tmdl
    database_tmdl = "database\n\tcompatibilityLevel: 1567\n"
    (DEF_DIR / "database.tmdl").write_text(database_tmdl, encoding="utf-8")

    # 5. expressions.tmdl (CRITICAL forward-slash absolute path)
    data_folder_path = resolve_data_folder_path()
    expressions_tmdl = (
        f'expression DataFolderPath = "{data_folder_path}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n'
        f"\tlineageTag: {stable_guid('expr:DataFolderPath')}\n\n"
        "\tannotation PBI_NavigationStepName = Navigation\n\n"
        "\tannotation PBI_ResultType = Text\n"
    )
    (DEF_DIR / "expressions.tmdl").write_text(expressions_tmdl, encoding="utf-8")

    # 6. model.tmdl (CRITICAL: zero indentation on ALL ref table & ref expression lines!)
    ordered_tables = list(tables.keys())
    query_order_json = json.dumps(["DataFolderPath"] + ordered_tables, separators=(",", ":"))
    model_lines = [
        "model Model",
        "\tculture: en-US",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tsourceQueryCulture: en-US",
        "\tdataAccessOptions",
        "\t\tlegacyRedirects",
        "\t\treturnErrorValuesAsNull",
        "",
        "\tannotation __PBI_TimeIntelligenceEnabled = 0",
        "",
        f"\tannotation PBI_QueryOrder = {query_order_json}",
        "",
    ]
    for tbl_name in ordered_tables:
        model_lines.append(f"ref table {tbl_name}")
    model_lines.append("ref expression DataFolderPath")
    model_lines.append("")
    (DEF_DIR / "model.tmdl").write_text("\n".join(model_lines), encoding="utf-8")

    # 7. relationships.tmdl (1:* single-direction from fact_* foreign keys to dim_* surrogate keys)
    rel_lines = []
    for spec in rel_specs:
        rel_id = stable_guid(f"rel:{spec['from_table']}.{spec['from_col']}->{spec['to_table']}.{spec['to_col']}")
        rel_lines.extend(
            [
                f"relationship {rel_id}",
                f"\tfromColumn: {spec['from_table']}.{spec['from_col']}",
                f"\ttoColumn: {spec['to_table']}.{spec['to_col']}",
                "",
            ]
        )
    (DEF_DIR / "relationships.tmdl").write_text("\n".join(rel_lines), encoding="utf-8")

    # 8. tables/*.tmdl
    measures = get_verified_measures()
    for tbl_name, tbl_df in tables.items():
        tmdl_content = write_tmdl_table(
            tbl_name, tbl_df, is_fact=(tbl_name == "fact_catalog_audit"), measures=measures, has_dim_date=has_dim_date
        )
        (TABLES_DIR / f"{tbl_name}.tmdl").write_text(tmdl_content, encoding="utf-8")


def write_python_visual_and_blueprint(tables: dict[str, pd.DataFrame], has_dim_date: bool, phase2_ml_ready: bool) -> None:
    """Save Power BI Python visual script and Z-Pattern dashboard blueprint inside powerbi_project/."""
    fact = tables["fact_catalog_audit"]
    total_bleed_mo = float(fact["total_bleed_mo"].sum())
    total_annual_bleed = total_bleed_mo * 12.0
    total_trapped_cap = float(fact["trapped_working_capital_usd"].sum())

    pbi_python_code = '''"""
Power BI Python Visual Script: Pareto Subcategory Bleed & Margin/Logistics Breakdown
==================================================================================
MANDATORY POWER BI VALUES WELL COLUMNS (drag these exact fields into Values):
  1. sku_id                (Granularity Key — MUST be included & set to "Don't summarize" to prevent Power BI auto-deduplication!)
  2. subcategory_clean     (from dim_category)
  3. website_clean         (from dim_channel)
  4. country_clean         (from dim_channel)
  5. total_bleed_mo        (from fact_catalog_audit)
  6. bleed_logistics_mo    (from fact_catalog_audit)
  7. bleed_margin_comp_mo  (from fact_catalog_audit)
  8. bleed_ltv_erosion_mo  (from fact_catalog_audit)
  9. bleed_trapped_cash_mo (from fact_catalog_audit)
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

# Power BI automatically injects `dataset` as a pandas.DataFrame (max 150,000 input rows)
df_vis = dataset.copy()
df_vis.columns = [c.strip().lower() for c in df_vis.columns]

# Enforce 150,000-row visual cap safety & preserve exact SKU granularity before aggregation
if "sku_id" in df_vis.columns:
    df_vis = df_vis.drop_duplicates(subset=["sku_id"])
df_vis = df_vis.head(150000)

# Safe pre-aggregation to subcategory grain for executive rendering
pareto = (
    df_vis.groupby("subcategory_clean", as_index=False)["total_bleed_mo"]
    .sum()
    .sort_values("total_bleed_mo", ascending=False)
    .reset_index(drop=True)
)
total_bleed = pareto["total_bleed_mo"].sum()
pareto["cum_pct"] = (pareto["total_bleed_mo"].cumsum() / total_bleed * 100.0) if total_bleed > 0 else 0.0
pareto["cum_prev"] = pareto["cum_pct"].shift(1, fill_value=0.0)
top12 = pareto.head(12).iloc[::-1]

# Strict 3-Color Executive Palette (Neutral Grey, Crimson Bleed, Royal Blue Benchmark)
COLOR_BLEED_RED = "#C0392B"
COLOR_BENCHMARK_BLUE = "#1B365D"
COLOR_NEUTRAL_GREY = "#718096"

fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=160)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

bar_colors = [COLOR_BLEED_RED if prev < 80.0 else COLOR_NEUTRAL_GREY for prev in top12["cum_prev"]]
bars = ax.barh(top12["subcategory_clean"], top12["total_bleed_mo"], color=bar_colors, height=0.68)

# Borderless executive styling
for spine in ("top", "right", "left", "bottom"):
    ax.spines[spine].set_visible(False)
ax.xaxis.grid(True, linestyle="--", alpha=0.25, color=COLOR_NEUTRAL_GREY)
ax.yaxis.grid(False)
ax.tick_params(axis="both", length=0, labelsize=9.5, labelcolor="#2D3748")
ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))

max_v = top12["total_bleed_mo"].max() if len(top12) else 1.0
ax.set_xlim(0, max_v * 1.24)

for bar, val, cum in zip(bars, top12["total_bleed_mo"], top12["cum_pct"]):
    ax.text(
        bar.get_width() + max_v * 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"${val:,.0f}/mo ({cum:.0f}% cum.)",
        va="center", ha="left", fontsize=8.5, fontweight="bold", color=COLOR_BENCHMARK_BLUE,
    )

ax.set_title(
    "Top 12 Subcategories Driving Monthly Bleed (Red = Top 80% Pareto Concentration)",
    loc="left", fontsize=11, fontweight="bold", color=COLOR_BENCHMARK_BLUE, pad=10,
)
plt.tight_layout()
plt.show()
'''
    (PBI_ROOT / "pbi_python_visual.py").write_text(pbi_python_code, encoding="utf-8")

    callout_section = (
        "### Conditional Bottom-Right Callout: Live ML Risk Alerts\n"
        "- Phase 2 predictive outputs detected and wired to SKU-level risk flags.\n"
        if phase2_ml_ready
        else
        "### Conditional Bottom-Right Callout: Data Telemetry Roadmap (Phase 2 ML Blocked)\n"
        "- **Status:** Phase 2 ML blocked due to **0 native transaction/date columns** and missing ERP/OMS telemetry.\n"
        "- **Bottom Temporal Slot Replacement:** Until `order_date`, `inventory_on_hand`, `unit_cogs`, `shipping_cost_usd`, "
        "`parcel_weight_grams`, `customer_id`, and `marketplace_fee_pct` are ingested, the bottom-right slot displays the "
        "**Data Telemetry Roadmap** and the bottom-left slot surfaces **Logistics Risk Class Exposure** instead of a synthetic time trend.\n"
    )

    blueprint_md = f"""# Power BI Executive Dashboard Blueprint (Z-Pattern & 3-Color Spec)

## 1. Canvas & Z-Pattern Layout Architecture (`1280 x 720`, 16:9)
The `Executive_Dashboard.Report` layout follows an executive **Z-Pattern visual hierarchy** to direct attention from global financial exposure down to actionable category/channel levers:

| Z-Zone | Coordinates (`x, y, w, h`) | Visual Type | Bound Model Objects (`table.field`) |
| :--- | :--- | :--- | :--- |
| **Header Spine** | `16, 10, 1248, 44` | `textbox` | Executive Command Center Title |
| **Top-Left Slicers** | `16, 64..568, 190, 128..182` | `slicer` (x4) | `dim_channel.country_clean`, `dim_channel.website_clean`, `dim_category.category_clean`, `dim_product_form.logistics_risk_class` |
| **Top KPI Strip** | `220..1064, 64, 198, 104` | `card` (x5) | `m_total_monthly_bleed_usd` (**${total_bleed_mo:,.2f}**), `m_annualized_bleed_usd` (**${total_annual_bleed:,.0f}**), `m_trapped_working_capital_usd` (**${total_trapped_cap:,.0f}**), `m_bleed_per_sku_usd`, `m_avg_sku_rating` |
| **Center-Left (Pareto)** | `220, 178, 540, 305` | `clusteredBarChart` | `dim_category.subcategory_clean` x `fact_catalog_audit.m_total_monthly_bleed_usd` |
| **Center-Right (Pillars)** | `774, 178, 490, 305` | `clusteredColumnChart` | `dim_channel.website_clean` x `m_logistics_bleed_mo`, `m_ltv_erosion_bleed_mo`, `m_margin_compression_bleed_mo`, `m_trapped_cash_bleed_mo` |
| **Bottom-Left (Logistics / Trend Slot)** | `220, 495, 540, 211` | `clusteredBarChart` | `dim_product_form.logistics_risk_class` x `m_logistics_bleed_mo`, `m_total_monthly_bleed_usd` *(or `dim_date` trend once temporal logs arrive)* |
| **Bottom-Right (Conditional Callout)** | `774, 495, 490, 211` | `textbox` | Phase 2 Telemetry Block Notice & Required ERP Fields |

## 2. Strict 3-Color Executive Palette
1. **Neutral Grey Baseline (`#F4F5F7` canvas, `#FFFFFF` card fill, `#E2E8F0` borders, `#4A5568` / `#718096` secondary text & long-tail bars):** Minimizes cognitive clutter across borders, grids, and non-critical categories.
2. **Crimson Red (`#C0392B`):** Reserved strictly for **financial bleed, trapped working capital, pricing corruptions, and Top-80% Pareto loss drivers**.
3. **Royal Blue (`#1B365D`):** Reserved strictly for **positive benchmarks (`m_avg_sku_rating`), executive titles, and healthy channel baselines**.

{callout_section}

## 3. Star Schema & Python Visual Integration
- **Star Schema Grain:** `fact_catalog_audit` (1 row per deduplicated catalog SKU, `12,555` rows) joined `1:*` single-direction to `dim_channel`, `dim_category`, `dim_brand`, and `dim_product_form`.
- **Optional Python Visual (`pbi_python_visual.py`):** Always drag `sku_id` (`Don't summarize`) into the Power BI Python Visual **Values** well to prevent silent row collapsing before pandas aggregation.
"""
    (PBI_ROOT / "dashboard_blueprint.md").write_text(blueprint_md, encoding="utf-8")


def main() -> None:
    audit_ctx = inspect_workspace_artifacts(WORKSPACE_DIR)
    tables, rel_specs, has_dim_date = build_star_schema(audit_ctx)
    write_pbip_project(tables, rel_specs, has_dim_date, audit_ctx["phase2_ml_ready"])
    write_python_visual_and_blueprint(tables, has_dim_date, audit_ctx["phase2_ml_ready"])

    pbip_win_path = os.path.abspath(PBI_ROOT / "Executive_Dashboard.pbip").replace("\\", "/")
    host_ws = os.environ.get("HOST_WORKSPACE_DIR", "").strip().replace("\\", "/")
    if host_ws and pbip_win_path.startswith("/workspace"):
        pbip_win_path = host_ws.rstrip("/") + pbip_win_path[len("/workspace"):]

    print("\n=== POWER BI PROJECT BUILD COMPLETE ===")
    print(f"DataFolderPath embedded in expressions.tmdl: {resolve_data_folder_path()}")
    print(
        f"Next Step (Windows Host): Double-click '{pbip_win_path}' in Windows Explorer to open "
        "Executive_Dashboard.pbip in Power BI Desktop — all Star Schema paths, TMDL measures, and Page 1 visuals are pre-wired."
    )


if __name__ == "__main__":
    main()
