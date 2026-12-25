# Central Asia tobacco-use analysis — review notes

## Main descriptive findings
- The WDI/WHO age-standardized current use prevalence series covers any tobacco product among adults aged 15+; it is not cigarette-only smoking.
- Four countries have comparable observed total estimates for both 2000 and 2024; all four declined over that span.
- 2024 total prevalence: Kazakhstan: 21.1%; Kyrgyz Republic: 22.2%; Uzbekistan: 16.3%; Turkmenistan: 5.4%.
- Tajikistan is missing from the tobacco series in this extract; no estimate is imputed.
- The male estimate exceeds the female estimate in each of the four countries with 2024 sex-stratified data.

## Interpretation and limitations
- The source provides only nine observed total values per available country from 2000–2024, not an annual series. Blank years and 2025 are missing, not zero.
- These data describe population-level estimates. They cannot identify individual-level determinants, subnational variation, or causal policy effects.
- Tax/price affordability, policy implementation, marketing exposure, cessation access and social norms are plausible topics for future testing, not causes established by this analysis.
- No machine-learning forecast is reported: the sparse panel is too small for defensible high-capacity models or SHAP interpretation.

## Reproducibility
Input: tobacco_central_asia_outputs/central_asia_tobacco_prevalence_wdi.csv.
Generated tables: country_prevalence_change_summary.csv, latest_sex_gap_summary.csv, prevalence_coverage_summary.csv.
Figures: tobacco_prevalence_trends.png, latest_country_prevalence.png, sex_stratified_prevalence_2024.png, prevalence_data_coverage.png.
Slide pages 13–21 are generated in revised_analysis_slides_13-21.pdf and assembled into the presentation while preserving original pages 1–12.

## Source review required before publication
Recheck the WDI indicator metadata, 2024 values, age-standardization, estimation method, and current data vintage. Cite the World Bank WDI indicator page and WHO GHO source explicitly.
