# Verified follow-up results

Generated on December 22, 2026, from commit [9077bdc9de0f](https://github.com/jihongcha/student-academic-performance-analysis/commit/9077bdc9de0f6bb01d8b4a7c3f3d5a1ad1f6350a) and the unchanged bundled data. See the [successful GitHub Actions run](https://github.com/jihongcha/student-academic-performance-analysis/actions/runs/51010318733) and [aggregate analysis artifact](https://github.com/jihongcha/student-academic-performance-analysis/actions/runs/51010318733/artifacts/17526137619) (14-day retention). This directory records aggregate results from the workflow logs, rounded to six decimals; the run also produces additional sensitivity analyses, per-fold metrics, plots and dependency/data-checksum manifest. Regenerate the full output at any time with `python -m src.run_analysis`.

## Main results

- **Cohort:** 1,044 course records; 230 failures (22.0%); 53 final grades of zero. Two subject files have different observed failure proportions: math 32.9%, Portuguese 15.4%.
- **Joint adjusted OLS:** workday alcohol level has an estimated -0.356 grade points per one-level increase (95% cluster-robust CI -0.709 to -0.002, nominal p=0.049). Weekend alcohol level has an estimated -0.140 points (95% CI -0.398 to +0.118, nominal p=0.286). The model R² is 0.142. The weekday association is weak and borderline; weekend's interval spans zero. Neither implies causation or confirms a robust effect after multiple comparisons.
- **No prior grades:** balanced linear SVM has the highest observed balanced accuracy among the fixed candidates (0.7134), with failure recall 0.7043 and precision 0.4175. The ordinary logistic model has higher overall accuracy (0.8017) but misses most failures (recall 0.2609).
- **Prior grades available:** balanced logistic regression has observed balanced accuracy 0.8965, failure recall 0.8913, AP 0.9085, and AUROC 0.9697 (fold means for ranking metrics). This is a different information regime, not a direct improvement in early prediction.

## Verification

- Five unit tests passed.
- Five held-out folds have zero overlapping proxy groups; each course record is scored exactly once.
- A second full run produced byte-identical aggregate CSV and JSON output files in the same pinned environment.
- All three portable historical notebooks executed in memory (final team report, supporting regression, supporting machine learning). Outputs were not written back to notebooks. Successful execution does not reproduce exact saved metrics or remedy the historical methodological issues.
- No single untouched external test cohort, verified unique IDs, or validated prospective measurement timeline is available. These are exploratory internal validation results, not evidence of intervention effectiveness or operational screening suitability.

See [methodology audit](../docs/methodology-audit.md) for scope, metrics and assumptions.
