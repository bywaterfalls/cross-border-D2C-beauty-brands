# Cross-Border D2C Beauty Catalog Audit & Executive Cost-of-Inaction BI Architecture

![Power BI](https://img.shields.io/badge/Power%20BI-PBIP%20%2B%20TMDL-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)
![Python](https://img.shields.io/badge/Python-3.11%20Audit%20Engine-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Data Model](https://img.shields.io/badge/Architecture-Kimball%20Star%20Schema-1B365D?style=for-the-badge)
![DAX](https://img.shields.io/badge/DAX-9%20Verified%20Measures-C0392B?style=for-the-badge)
![ML Gate](https://img.shields.io/badge/ML%20Readiness%20Gate-Audited%20%26%20Enforced-4A5568?style=for-the-badge)

An enterprise-grade **Data Quality Audit, Financial Cost-of-Inaction Engine, and Git-Ready Power BI Developer Mode (`.pbip` + TMDL + PBIR)** solution engineered for multi-channel, cross-border D2C beauty brands operating across North America and APAC marketplaces.

---

## Data Privacy Disclaimer

All data within this repository has been fully anonymized and synthesized to protect client confidentiality.

---

## The Enterprise Business Case

### Client Problem & Operational Bottlenecks
A cross-border D2C beauty portfolio spanning `12,615` marketplace catalog listings across **India** and **USA** channels (`Amazon`, `Flipkart`, `Sephora`, `Ulta`) suffered from severe catalog corruption and zero-visibility unit economics — resulting in a **Data Health Score of Grade D (`60.7 / 100`)**:
- **Pricing & Channel Corruption:** `335` Flipkart listings misattributed to `amazon.in` URLs, `317` missing price feeds, `40` per-100ml unit-price scrape misfeeds (down to `INR 1.70`), and `24` extreme `>20x` price outliers (up to `INR 94,099`).
- **Blind Dimensional & Hazmat Logistics:** `3,761` SKUs (`30.0%`) missing or carrying ambiguous size units across `5,934` leak-prone liquids/serums and `1,501` flammable perfumes/aerosols.
- **Trapped Cash & LTV Erosion:** `1,816` zero-velocity SKUs (`14.5%`) tying up working capital, `800` toxic low-rated (`< 3.5` star) high-velocity return magnets, `54` column-shifted Flipkart ratings, and `920` UTF-8 mojibake records degrading search discoverability.

### Architectural Solution Delivered
1. **Phase 1 -- Autonomous Audit, Pareto Diagnostics & ML Readiness Gate (`scripts/phase1_audit.py`):**
   - Dynamically cleaned and deduplicated `12,615` raw rows into `12,555` canonical SKUs, auto-detected embedded USD/INR FX alignment (`81.70 INR/USD`), recovered shifted ratings, standardized imperial/metric packaging sizes, and isolated high-signal business fields while dropping `4` noisy scraper columns.
   - Executed an automated **ML Readiness Gate** that formally **blocked Phase 2 Predictive ML** (`0` native business date columns and `0/17` ERP/OMS/logistics telemetry fields), routing the client directly to high-ROI BI execution and a clear telemetry roadmap.
2. **Phase 3 -- Automated Star Schema & `.pbip` + TMDL + PBIR Deployment (`scripts/build_powerbi_project.py`):**
   - Programmatically generated a normalized 5-table Kimball Star Schema (`fact_catalog_audit` + `dim_channel`, `dim_category`, `dim_brand`, `dim_product_form`), `9` collision-safe `m_*` DAX measures in TMDL, and a zero-touch Z-Pattern Page 1 layout inside `Executive_Dashboard.Report/report.json`.

### Quantified Financial Impact (Cost of Inaction)
- **Total Monthly Cost of Inaction:** **`$56,898.43 / month`** (**`$682,781.13 / year`**)
  - **Logistic Optimization:** `$27,426.99/mo` (`48.2%` of total bleed)
  - **Maximizing Lifetime Value (LTV):** `$14,471.81/mo` (`25.4%` of total bleed)
  - **Stopping Margin Compression:** `$11,176.91/mo` (`19.6%` of total bleed)
  - **Trapped Cash Mechanics:** `$3,822.72/mo` (`6.7%` of total bleed; **`$152,908.79`** in frozen working capital)
- **Pareto (80/20) Concentration:** Top **`12 of 36` subcategories (`33.3%`) drive `84.0%` of total losses**, led by `perfume` (`$9,002.24/mo`) and `Amazon` (`$32,202.10/mo`).

---

## Architecture & Visuals

### Pipeline Architecture
```mermaid
flowchart LR
    A["Raw Multi-Channel Catalog CSV"] --> B["Phase 1: Dockerized Audit & Cleaning"]
    B --> C{"ML Readiness Gate"}
    C -- "Blocked: 0 Date/ERP Telemetry" --> D["Data Telemetry Roadmap Callout"]
    C -- "Passed: Clean Catalog Parquet" --> E["Phase 3: Star Schema CSV Export"]
    E --> F["TMDL Semantic Model + 9 m_ DAX Measures"]
    F --> G["PBIR Z-Pattern Executive Dashboard (.pbip)"]
    D --> G
```

### Executive Dashboard Preview (Z-Pattern Power BI Page 1)
![Executive Dashboard Overview](docs/screenshots/executive_dashboard_overview.png)

### Pareto (80/20) Financial Bleed & Strategic Pillar Breakdown
![Pareto Financial Bleed](docs/screenshots/pareto_financial_bleed.png)

![Monthly Financial Bleed by Pillar and Channel](docs/screenshots/pillar_and_channel_bleed.png)

### Correlation, Leakage Audit & Pricing Anomaly Map
![Correlation Matrix and Pricing Anomaly Map](docs/screenshots/correlation_and_anomaly_map.png)

### Kimball Star Schema & 1:* Semantic Model Relationships
![Star Schema Model Relationships](docs/screenshots/star_schema_relationships.png)

### Repository Directory Tree
```text
powerbi_project/
|-- .gitignore                                 # Excludes full CSVs/.env; tracks .pbip, .tmdl & sample_data/
|-- README.md                                  # Corporate Proof-of-Capability case study & quickstart
|-- Executive_Dashboard.pbip                   # Power BI Project entry point (Developer Mode)
|-- dashboard_blueprint.md                     # Z-Pattern layout & strict 3-color executive spec
|-- pbi_python_visual.py                       # Granularity-safe Power BI Python Pareto visual
|-- Executive_Dashboard.Report/
|   |-- definition.pbir                        # Report-to-SemanticModel pointer
|   `-- report.json                            # Pre-wired Page 1 visualContainers (KPIs, slicers, bars, callout)
|-- Executive_Dashboard.SemanticModel/
|   |-- definition.pbism                       # TMDL semantic model descriptor (v4.2)
|   `-- definition/
|       |-- database.tmdl                      # Compatibility level 1567
|       |-- expressions.tmdl                   # Forward-slash DataFolderPath M parameter
|       |-- model.tmdl                         # Flush-left ref table/expression manifest
|       |-- relationships.tmdl                 # 1:* single-direction Star Schema joins
|       `-- tables/
|           |-- dim_brand.tmdl
|           |-- dim_category.tmdl
|           |-- dim_channel.tmdl
|           |-- dim_product_form.tmdl
|           `-- fact_catalog_audit.tmdl        # Contains 9 verified m_* DAX measures
|-- sample_data/                               # Tracked anonymized 25-row Star Schema demo + data dictionary
|   |-- data_dictionary.md
|   |-- dim_brand.csv
|   |-- dim_category.csv
|   |-- dim_channel.csv
|   |-- dim_product_form.csv
|   `-- fact_catalog_audit.csv
|-- docs/
|   |-- phase1_executive_report.md             # Dynamic Phase 1 audit output report
|   `-- screenshots/                           # Executive dashboard & Phase 1 analytical charts
|       |-- correlation_and_anomaly_map.png
|       |-- executive_dashboard_overview.png
|       |-- pareto_financial_bleed.png
|       |-- pillar_and_channel_bleed.png
|       `-- star_schema_relationships.png
|-- scripts/
|   |-- phase1_audit.py                        # Modular Phase 1 cleaning, Pareto & readiness script
|   `-- build_powerbi_project.py               # Automated Star Schema, TMDL & PBIR generator
`-- star_schema/                               # Git-ignored full production CSVs generated on build
```

---

## Technical Quickstart

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/bywaterfalls/cross-border-D2C-beauty-brands.git
   cd cross-border-D2C-beauty-brands
   ```
2. **Inspect Power BI Developer Mode Files Locally (TMDL + PBIR):**
   ```bash
   # Inspect semantic model relationships and DAX measures without opening Power BI Desktop
   ls Executive_Dashboard.SemanticModel/definition/tables/
   cat Executive_Dashboard.SemanticModel/definition/relationships.tmdl
   ```
3. **Demo Immediately Using Anonymized `sample_data/`:**
   - Open `Executive_Dashboard.pbip` in **Power BI Desktop** (Windows, Developer Mode enabled).
   - Navigate to **Transform data -> Edit parameters**, set `DataFolderPath` to `<local-repo-path>/sample_data` (using forward slashes `/`), and click **Refresh** to render all visuals from the tracked anonymized sample tables.
   - *(Optional)* To rebuild full local `star_schema/` outputs from your own Phase 1 parquet file, run `python scripts/build_powerbi_project.py`.

---

## Work With Us

Our firm specializes in solving data bottlenecks and scaling BI infrastructure. To explore how we can implement this architecture for your organization, reach out at [Insert Company Email/Website].
