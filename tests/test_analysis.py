import unittest
import numpy as np
import pandas as pd
from sklearn.base import clone
from src.data import load_data,audit_counts,LINK
from src.prediction import FEATURES,models,splits

class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_data()

    def test_data_retains_all_outcomes(self):
        a=audit_counts(self.data)
        self.assertEqual(a['course_records'],1044)
        self.assertEqual(a['proxy_groups'],662)
        self.assertEqual(a['cross_subject_join_pairs'],382)
        self.assertEqual(a['ambiguous_shared_signatures'],8)
        self.assertEqual(a['zero_final_grades'],53)
        self.assertEqual(a['failures'],230)
        self.assertTrue((self.data.loc[self.data.G3==0,'fail']==1).all())

    def test_proxy_groups_are_not_unique_ids(self):
        self.assertTrue((self.data.groupby(LINK).group.nunique()==1).all())
        self.assertGreater(self.data.groupby('group').size().max(),2)

    def test_folds_are_disjoint_exhaustive_and_repeatable(self):
        first, second=splits(self.data),splits(self.data)
        seen=[]
        for (tr,te),(tr2,te2) in zip(first,second):
            self.assertFalse(set(self.data.iloc[tr].group)&set(self.data.iloc[te].group))
            np.testing.assert_array_equal(tr,tr2)
            np.testing.assert_array_equal(te,te2)
            seen.extend(te)
        self.assertEqual(sorted(seen),list(range(len(self.data))))

    def test_feature_timing_and_target_exclusions(self):
        for features in FEATURES.values():
            self.assertFalse({'G3','fail','group','ID_m','ID_p','absences'}&set(features))
        self.assertFalse({'G1','G2'}&set(FEATURES['no_prior_grades']))
        self.assertTrue({'G1','G2'}<=set(FEATURES['prior_grades_available']))

    def test_preprocessing_fits_training_only_and_handles_unknowns(self):
        tr,te=splits(self.data)[0]
        features=FEATURES['no_prior_grades']
        x=self.data[features]
        y=self.data.fail
        baseline=models(features)['logistic']
        fitted=clone(baseline).fit(x.iloc[tr],y.iloc[tr])
        prep=fitted.named_steps['preprocess']
        old_mean=prep.named_transformers_['numeric'].named_steps['scale'].mean_.copy()
        old_categories=[c.copy() for c in prep.named_transformers_['categorical'].named_steps['encode'].categories_]
        test=x.iloc[te].copy()
        test['age']=999
        test['school']='UNKNOWN'
        fitted.predict(test)
        np.testing.assert_array_equal(old_mean,prep.named_transformers_['numeric'].named_steps['scale'].mean_)
        for a,b in zip(old_categories,prep.named_transformers_['categorical'].named_steps['encode'].categories_):
            np.testing.assert_array_equal(a,b)
        # All original training data are complete; scaler should use only training means.
        nums=prep.transformers_[0][2]
        np.testing.assert_allclose(old_mean,x.iloc[tr][nums].mean().to_numpy())

if __name__=='__main__':
    unittest.main()
