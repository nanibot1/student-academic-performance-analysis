"""Exploratory associations, not causal estimates."""
import pandas as pd
import statsmodels.formula.api as smf

# Adjustment chosen for this follow-up, not from held-out model performance.
# Avoid conditioning on prior grades, absences and potential mediators.
CONTROLS = 'C(school) + C(sex) + age + C(address) + C(Medu) + C(Fedu) + C(Pstatus) + C(famsize)'

def fit_associations(data):
    coefficients, tests = [], []
    for population, sample in [('pooled',data),('Math',data[data.subject=='Math']),
                                ('Portuguese',data[data.subject=='Portuguese'])]:
        adjustment = CONTROLS + (' + C(subject)' if population=='pooled' else '')
        for label, formula in [
            ('unadjusted_joint','G3 ~ Dalc + Walc'),
            ('adjusted_joint','G3 ~ Dalc + Walc + '+adjustment),
            ('adjusted_categorical','G3 ~ C(Dalc) + C(Walc) + '+adjustment)]:
            fit = smf.ols(formula,data=sample,missing='raise').fit(
                cov_type='cluster',cov_kwds={'groups':sample.group,'use_correction':True},use_t=True)
            ci = fit.conf_int()
            for term in fit.params.index:
                if term in ['Dalc','Walc'] or term.startswith(('C(Dalc)','C(Walc)')):
                    coefficients.append(dict(population=population,model=label,term=term,
                        n=int(fit.nobs),groups=sample.group.nunique(),estimate=fit.params[term],
                        ci_low=ci.loc[term,0],ci_high=ci.loc[term,1],
                        p_nominal=fit.pvalues[term],r_squared=fit.rsquared))
            if label=='adjusted_categorical':
                table=fit.wald_test_terms(scalar=True).table
                for term in ['C(Dalc)','C(Walc)']:
                    tests.append(dict(population=population,term=term,
                        statistic=float(table.loc[term,'statistic']),
                        p_nominal=float(table.loc[term,'pvalue'])))
    return pd.DataFrame(coefficients),pd.DataFrame(tests)
