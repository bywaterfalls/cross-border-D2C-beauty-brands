"""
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
