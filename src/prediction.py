"""Fixed, group-held-out prediction comparisons; failure is the positive class."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42
N_SPLITS = 5
CATEGORICAL = ['school','sex','address','schoolsup','famsup','nursery','higher','internet','subject']
NUMERIC = ['age','Medu','Fedu','Dalc','Walc','failures','freetime']
FEATURES = {'no_prior_grades': CATEGORICAL + NUMERIC,
            'prior_grades_available': CATEGORICAL + NUMERIC + ['G1','G2']}

def models(features):
    cats = [c for c in CATEGORICAL if c in features]
    nums = [c for c in features if c not in cats]
    prep = ColumnTransformer([
        ('numeric', Pipeline([('impute',SimpleImputer(strategy='median')),
                              ('scale',StandardScaler())]), nums),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                  ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cats)])
    estimators = {
        'majority_baseline': DummyClassifier(strategy='most_frequent'),
        'logistic': LogisticRegression(C=1, max_iter=2000, random_state=SEED),
        'logistic_balanced': LogisticRegression(C=1, class_weight='balanced', max_iter=2000, random_state=SEED),
        'linear_svm_balanced': SVC(kernel='linear', C=1, class_weight='balanced', random_state=SEED)
    }
    return {name: Pipeline([('preprocess',clone(prep)),('classifier',model)])
            for name,model in estimators.items()}

def splits(data):
    y, groups = data.fail.to_numpy(), data.group.to_numpy()
    cv = StratifiedGroupKFold(n_splits=N_SPLITS,shuffle=True,random_state=SEED)
    result = list(cv.split(np.zeros(len(data)),y,groups))
    seen = np.zeros(len(data),dtype=int)
    for tr,te in result:
        assert not set(groups[tr]).intersection(groups[te])
        assert len(np.unique(y[tr])) == len(np.unique(y[te])) == 2
        seen[te] += 1
    assert np.all(seen == 1)
    return result

def threshold_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=len(y),failures=int(sum(y)),accuracy=accuracy_score(y,pred),
                balanced_accuracy=balanced_accuracy_score(y,pred),
                failure_precision=precision_score(y,pred,zero_division=0),
                failure_recall=recall_score(y,pred,zero_division=0),
                failure_f1=f1_score(y,pred,zero_division=0),
                pass_recall=recall_score(y,pred,pos_label=0,zero_division=0),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def evaluate(data):
    y = data.fail.to_numpy()
    folds = splits(data)
    metrics, fold_metrics, subject_metrics, split_counts = [], [], [], []
    for i, (tr,te) in enumerate(folds,1):
        split_counts.append(dict(fold=i,train_rows=len(tr),test_rows=len(te),
            train_groups=data.iloc[tr].group.nunique(),test_groups=data.iloc[te].group.nunique(),
            test_failures=int(y[te].sum()),group_overlap=0))
    for regime,features in FEATURES.items():
        x = data[features]
        for name, pipe in models(features).items():
            oof = np.full(len(data),-1,dtype=int)
            ap, auc = [], []
            for i,(tr,te) in enumerate(folds,1):
                fitted = clone(pipe).fit(x.iloc[tr],y[tr])
                pred = fitted.predict(x.iloc[te])
                score = (fitted.decision_function(x.iloc[te]) if hasattr(fitted,'decision_function')
                         else fitted.predict_proba(x.iloc[te])[:,1])
                oof[te] = pred
                a = average_precision_score(y[te],score)
                u = roc_auc_score(y[te],score)
                ap.append(a); auc.append(u)
                fold_metrics.append(dict(regime=regime,model=name,fold=i,
                    average_precision=a,auroc=u,**threshold_metrics(y[te],pred)))
            assert np.isin(oof,[0,1]).all()
            metrics.append(dict(regime=regime,model=name,mean_fold_ap=np.mean(ap),
                mean_fold_auroc=np.mean(auc),**threshold_metrics(y,oof)))
            for subject in ['Math','Portuguese']:
                mask = data.subject.to_numpy() == subject
                subject_metrics.append(dict(regime=regime,model=name,subject=subject,
                    **threshold_metrics(y[mask],oof[mask])))
    return tuple(pd.DataFrame(rows) for rows in (metrics,fold_metrics,subject_metrics,split_counts))
