# Alcohol Consumption and Student Academic Performance

*Cheers or Tears: Understanding the Influence of Alcohol on Student Grades* — COGS 108: Data Science in Practice, UC San Diego, Winter 2024.

## Overview

This group research project investigates associations between alcohol consumption and secondary-school academic performance. It combines exploratory data analysis, statistical inference and supervised learning to study how self-reported weekday and weekend alcohol consumption relates to final grades, while considering other student and family characteristics.

- **Research question:** How is alcohol consumption associated with final grades, failure rates and academic engagement?
- **Data:** UCI Student Performance dataset (395 mathematics and 649 Portuguese-language course records; these are not necessarily distinct students).
- **Methods:** data cleaning and linkage, exploratory visualization, hypothesis testing, ordinary least squares (OLS) regression and support vector machine (SVM) classification of pass/fail outcomes.

## Findings

The team's OLS analyses reported a negative association between weekday and weekend alcohol consumption and final grades, including comparisons that adjusted for selected potential confounders. The reported low R-squared values indicate that alcohol measures alone explain limited variation in grades. The team also explored class weighting for pass/fail prediction.

These are observational associations, not evidence that alcohol consumption causally changes an individual's grades. The data come from two Portuguese secondary schools, and results may not generalize to other populations. The notebooks preserve the original course analysis; this portfolio reorganization is not a new validation or replication study.

## My contributions

Ji Hong Cha contributed to exploratory analyses of residential location, school and family support, educational aspirations and nursery attendance; the first part of predictive modeling; research ethics and privacy; and sections of the discussion and conclusion. The supporting notebooks document exploratory regression and machine-learning work; the final notebook is the collaborative report.

**Team:** Sheily Lim, Annie Tang, Ka Chun Leung, Victor Hsiao and Ji Hong Cha. Full contribution statements are included at the end of the final report. The original report opted into public sharing.

## Repository contents

| File | Description |
|---|---|
| [Final project notebook](notebooks/final_project.ipynb) | Submitted group report and saved original analysis outputs, with portable data paths |
| [Regression analysis](individual-contributions/regression_analysis.ipynb) | Supporting exploratory regression notebook |
| [Machine learning](individual-contributions/machine_learning.ipynb) | Supporting SVM modeling notebook; includes teammate-attributed material |
| [Data documentation](data/README.md) | Dataset provenance, attribution and scope |
| [Requirements](requirements.txt) | Suggested compatible Python environment |
| [Original submitted notebook](FinalProject_Group047_WI24.ipynb) | Unmodified archival copy with original relative paths; use the organized final notebook above to run the project |

## Run locally

From the repository root, use Python 3.11 and install the supplied dependencies:

```bash
python -m venv .venv
# Activate .venv for your operating system, then:
python -m pip install -r requirements.txt
jupyter lab
```

Open `notebooks/final_project.ipynb` and select the Python environment. The data are included in `data/`. Run cells in order. The supporting analysis notebooks are historical working files, not independently validated production pipelines. The original team results have not been rerun for this reorganization.

## Data and attribution

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The comma-separated versions in this repository were used in the original project; see [data/README.md](data/README.md). Dataset licensing does not automatically license the team's notebooks.
