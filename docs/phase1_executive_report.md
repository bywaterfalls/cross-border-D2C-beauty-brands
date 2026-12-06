# Phase 1 Executive Data Audit & Cost of Inaction Report

## 1. Data Health Score: **Grade D (60.7 / 100)**
| Audit Dimension | Score (Max 20) | Observed Diagnostic Evidence |
| :--- | :---: | :--- |
| Schema & Encoding Integrity | 14.4 | 124 malformed UTF-8 lines; 920 mojibake SKUs; 54 column-shifted Flipkart ratings; 335 Flipkart listings pointing to `amazon.in` |
| Completeness & Signal Density | 12.9 | 4/15 columns dropped as noisy (`title-href`, `ingredients`, `color`, `type`); 30.0% missing/ambiguous `size`; 317 missing prices |
| Validity & Outlier Cleanliness | 18.9 | 40 under-floor unit-price scrape errors; 24 >20x extreme price spikes; 8 impossible ratings > 5.0; 41 zero-size SKUs |
| Consistency & Deduplication | 14.5 | 60 exact duplicate rows + 311 duplicate URLs; 101 brand case collisions; 354 imperial-unit conversions; FX auto-detected at `₹81.70/USD` |
| Enterprise & Temporal Telemetry | 0.0 | 0/17 required ERP/LTV/logistics fields present; 0 business date columns |

## 2. Key Findings (Data Anomalies -> Business Risks)
- **Channel Misattribution & Pricing Feed Corruption Drive Immediate Margin Compression:** 335 Flipkart records link to `www.amazon.in`, 317 SKUs lack prices altogether, 40 Indian listings ingested per-100ml/unit scrape prices (down to `₹1.70`) instead of pack prices, and 24 SKUs carry >20x price spikes (up to `₹94,099`)—directly causing Buy-Box suppression, automated repricer losses, and `$11,176.91/month` in margin leakage.
- **Blind Dimensional Telemetry & Hazmat Exposure Inflate Cross-Border Freight Costs:** 3,761 SKUs (30.0% of the deduplicated catalog) lack standardized metric volume/weight (`size` missing, zero, or ambiguous `'s'`/`count`), forcing 3PLs onto worst-case DIM-weight billing across a catalog heavily skewed toward leak-prone liquids/serums (`5,934` SKUs) and flammable perfumes/aerosols (`1,501` SKUs), bleeding `$27,426.99/month`.
- **Zero-Velocity Assortment Bloat & Toxic Low-Rated SKUs Trap Cash and Erode LTV:** 1,816 SKUs (14.5% of catalog) carry zero or unverified review velocity—tying up an estimated `$152,908.79` in stagnant working capital—while 800 high-velocity SKUs rated `< 3.5` stars trigger elevated reverse-logistics returns and churn, compounded by `920` mojibake-corrupted product/brand records hurting search discoverability.

## 3. Cost of Inaction: **$56,898.43 / month ($682,781.13 / year)**
- **Stopping Margin Compression:** `$11,176.91/month` (`19.6%` of total bleed)
- **Logistic Optimization:** `$27,426.99/month` (`48.2%` of total bleed)
- **Maximizing Lifetime Value (LTV):** `$14,471.81/month` (`25.4%` of total bleed)
- **Trapped Cash Mechanics:** `$3,822.72/month` (`6.7%` of total bleed; `$152,908.79` tied up in dead/phantom inventory)
- **Pareto (80/20) Concentration:** Top **12 of 36** subcategories (**33.3%**) drive **84.0%** of all monthly losses, led by **`perfume`** (`$9,002.24/month`, `15.8%`) and **`Amazon`** (`$32,202.10/month`).

## 4. ML Readiness Check: **No**
- **Verdict:** **No** — This dataset is a static scraped marketplace catalog snapshot (`12,615` raw listings across India & USA), **not** operational D2C transaction/ERP telemetry. Attempting to train Phase 2 predictive ML models on this file would also suffer from deterministic collinearity (`country==USA` vs `website==Ulta`, `r = 1.000`), target-derived leakage, and duplicate-group leakage.
- **Missing Telemetry Required to Unlock Phase 2 ML:**
  - **Trapped Cash Mechanics:** missing `inventory_on_hand, units_sold_velocity, unit_cogs, reorder_lead_time_days`
  - **Logistic Optimization:** missing `shipping_cost_usd, parcel_weight_grams, fulfillment_origin, return_rto_rate`
  - **Maximizing Lifetime Value (LTV):** missing `customer_id, order_id, order_date, repeat_purchase_flag, cac_usd`
  - **Stopping Margin Compression:** missing `landed_cogs_usd, marketplace_fee_pct, promo_discount_usd, ad_spend_roas`
  - **Temporal Time-Series:** `0` transaction/order date columns present (only a 13-day Amazon URL `qid` crawl timestamp exists).
