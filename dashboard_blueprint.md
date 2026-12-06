# Power BI Executive Dashboard Blueprint (Z-Pattern & 3-Color Spec)

## 1. Canvas & Z-Pattern Layout Architecture (`1280 x 720`, 16:9)
The `Executive_Dashboard.Report` layout follows an executive **Z-Pattern visual hierarchy** to direct attention from global financial exposure down to actionable category/channel levers:

| Z-Zone | Coordinates (`x, y, w, h`) | Visual Type | Bound Model Objects (`table.field`) |
| :--- | :--- | :--- | :--- |
| **Header Spine** | `16, 10, 1248, 44` | `textbox` | Executive Command Center Title |
| **Top-Left Slicers** | `16, 64..568, 190, 128..182` | `slicer` (x4) | `dim_channel.country_clean`, `dim_channel.website_clean`, `dim_category.category_clean`, `dim_product_form.logistics_risk_class` |
| **Top KPI Strip** | `220..1064, 64, 198, 104` | `card` (x5) | `m_total_monthly_bleed_usd` (**$56,898.43**), `m_annualized_bleed_usd` (**$682,781**), `m_trapped_working_capital_usd` (**$152,909**), `m_bleed_per_sku_usd`, `m_avg_sku_rating` |
| **Center-Left (Pareto)** | `220, 178, 540, 305` | `clusteredBarChart` | `dim_category.subcategory_clean` x `fact_catalog_audit.m_total_monthly_bleed_usd` |
| **Center-Right (Pillars)** | `774, 178, 490, 305` | `clusteredColumnChart` | `dim_channel.website_clean` x `m_logistics_bleed_mo`, `m_ltv_erosion_bleed_mo`, `m_margin_compression_bleed_mo`, `m_trapped_cash_bleed_mo` |
| **Bottom-Left (Logistics / Trend Slot)** | `220, 495, 540, 211` | `clusteredBarChart` | `dim_product_form.logistics_risk_class` x `m_logistics_bleed_mo`, `m_total_monthly_bleed_usd` *(or `dim_date` trend once temporal logs arrive)* |
| **Bottom-Right (Conditional Callout)** | `774, 495, 490, 211` | `textbox` | Phase 2 Telemetry Block Notice & Required ERP Fields |

## 2. Strict 3-Color Executive Palette
1. **Neutral Grey Baseline (`#F4F5F7` canvas, `#FFFFFF` card fill, `#E2E8F0` borders, `#4A5568` / `#718096` secondary text & long-tail bars):** Minimizes cognitive clutter across borders, grids, and non-critical categories.
2. **Crimson Red (`#C0392B`):** Reserved strictly for **financial bleed, trapped working capital, pricing corruptions, and Top-80% Pareto loss drivers**.
3. **Royal Blue (`#1B365D`):** Reserved strictly for **positive benchmarks (`m_avg_sku_rating`), executive titles, and healthy channel baselines**.

### Conditional Bottom-Right Callout: Data Telemetry Roadmap (Phase 2 ML Blocked)
- **Status:** Phase 2 ML blocked due to **0 native transaction/date columns** and missing ERP/OMS telemetry.
- **Bottom Temporal Slot Replacement:** Until `order_date`, `inventory_on_hand`, `unit_cogs`, `shipping_cost_usd`, `parcel_weight_grams`, `customer_id`, and `marketplace_fee_pct` are ingested, the bottom-right slot displays the **Data Telemetry Roadmap** and the bottom-left slot surfaces **Logistics Risk Class Exposure** instead of a synthetic time trend.


## 3. Star Schema & Python Visual Integration
- **Star Schema Grain:** `fact_catalog_audit` (1 row per deduplicated catalog SKU, `12,555` rows) joined `1:*` single-direction to `dim_channel`, `dim_category`, `dim_brand`, and `dim_product_form`.
- **Optional Python Visual (`pbi_python_visual.py`):** Always drag `sku_id` (`Don't summarize`) into the Power BI Python Visual **Values** well to prevent silent row collapsing before pandas aggregation.
