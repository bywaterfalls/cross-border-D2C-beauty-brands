# Star Schema Data Dictionary (Anonymized Sample & Production Spec)

All tables use strict lowercase `snake_case` naming and join `1:*` single-direction from `dim_*` surrogate primary keys to `fact_catalog_audit` foreign keys.

## Tables & Keys

| Table | Role | Primary Key | Row Count (Full / Sample) | Description |
| :--- | :--- | :--- | :---: | :--- |
| `fact_catalog_audit` | Fact | `sku_id` | 12,555 / 25 | Deduplicated catalog SKU economics, risk flags, and 4-pillar monthly bleed estimates |
| `dim_channel` | Dimension | `channel_key` | 4 / 4 | Marketplace channel (`website_clean`), geography (`country_clean`), and cross-border tier |
| `dim_category` | Dimension | `category_key` | 41 / 6 | `category_clean` x `subcategory_clean` hierarchy + Pareto 80/20 driver classification |
| `dim_brand` | Dimension | `brand_key` | 1,645 / 5 | Canonicalized brand identity + assortment depth tier (`Flagship`, `Mid-Tier`, `Long-Tail`) |
| `dim_product_form` | Dimension | `form_key` | 25 / 5 | Physical form (`liquid`, `aerosol`, `cream`, etc.) + 3PL logistics risk classification |

## Verified Executive DAX Measures (`m_*` on `fact_catalog_audit`)

| Measure Name | Formula Summary | Format |
| :--- | :--- | :--- |
| `m_total_monthly_bleed_usd` | `SUM(fact_catalog_audit[total_bleed_mo])` | `$#,0.00` |
| `m_annualized_bleed_usd` | `[m_total_monthly_bleed_usd] * 12` | `$#,0` |
| `m_trapped_working_capital_usd` | `SUM(fact_catalog_audit[trapped_working_capital_usd])` | `$#,0` |
| `m_bleed_per_sku_usd` | `DIVIDE(SUM(fact_catalog_audit[total_bleed_mo]), COUNTROWS(fact_catalog_audit), 0)` | `$#,0.00` |
| `m_avg_sku_rating` | `AVERAGE(fact_catalog_audit[rating_clean])` | `0.00` |
| `m_logistics_bleed_mo` | `SUM(fact_catalog_audit[bleed_logistics_mo])` | `$#,0` |
| `m_ltv_erosion_bleed_mo` | `SUM(fact_catalog_audit[bleed_ltv_erosion_mo])` | `$#,0` |
| `m_margin_compression_bleed_mo` | `SUM(fact_catalog_audit[bleed_margin_comp_mo])` | `$#,0` |
| `m_trapped_cash_bleed_mo` | `SUM(fact_catalog_audit[bleed_trapped_cash_mo])` | `$#,0` |
