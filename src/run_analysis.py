"""Reproducible aggregate-only analysis of the bundled data."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from importlib.metadata import version
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .data import ROOT,load_data,audit_counts
from .prediction import evaluate,SEED,N_SPLITS
from .association import fit_associations

def save(frame,path):
    frame.to_csv(path,index=False,float_format='%.6f')

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    data = load_data()
    audit = audit_counts(data)
    assert audit['course_records'] == 1044 and audit['zero_final_grades'] == 53
    stats = data.groupby('subject').agg(records=('G3','size'),mean_grade=('G3','mean'),
        failures=('fail','sum'),failure_rate=('fail','mean'),zero_grades=('G3',lambda s:(s==0).sum())).reset_index()
    save(stats,out/'descriptive.csv')
    # Ordinal scale means are descriptive; small groups are not shown.
    profiles = []
    for alcohol in ['Dalc','Walc']:
        tab = data.groupby(['subject',alcohol]).G3.agg(['size','mean','std']).reset_index()
        tab = tab.rename(columns={alcohol:'level','size':'n','mean':'mean_grade','std':'sd'})
        tab = tab[tab.n>=10].assign(measure=alcohol)
        profiles.append(tab)
    import pandas as pd
    profile = pd.concat(profiles,ignore_index=True)
    save(profile,out/'alcohol_descriptives.csv')
    coeff, tests = fit_associations(data)
    save(coeff,out/'association_coefficients.csv')
    save(tests,out/'categorical_tests.csv')
    metrics,folds,subjects,split_counts = evaluate(data)
    for name,frame in [('prediction_metrics',metrics),('fold_metrics',folds),
                       ('subject_metrics',subjects),('fold_counts',split_counts)]:
        save(frame,out/(name+'.csv'))
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,measure in zip(axes,['Dalc','Walc']):
        for subject,style in [('Math','o-'),('Portuguese','s--')]:
            d=profile[(profile.measure==measure)&(profile.subject==subject)]
            ax.plot(d.level,d.mean_grade,style,label=subject)
        ax.set(title='Weekday' if measure=='Dalc' else 'Weekend',xlabel='Reported alcohol level (1–5)',
               xticks=range(1,6),ylim=(0,20))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean final grade (0–20)')
    axes[1].legend()
    fig.suptitle('Descriptive association by subject (groups with n ≥ 10)')
    fig.tight_layout(); fig.savefig(out/'alcohol_and_grades.png',dpi=160); plt.close(fig)
    primary=coeff[(coeff.population=='pooled')&(coeff.model=='adjusted_joint')]
    fig,ax=plt.subplots(figsize=(7,3))
    ax.errorbar(primary.estimate,[0,1],xerr=[primary.estimate-primary.ci_low,
        primary.ci_high-primary.estimate],fmt='o',capsize=4)
    ax.axvline(0,color='gray',linestyle='--'); ax.set_yticks([0,1],['Weekday','Weekend'])
    ax.set_xlabel('Adjusted grade difference per one ordinal level (95% CI)')
    ax.set_title('Joint association model, all course records')
    fig.tight_layout(); fig.savefig(out/'adjusted_associations.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,(name,d) in zip(axes,metrics.groupby('regime',sort=False)):
        x=np.arange(len(d))
        ax.bar(x-.18,d.balanced_accuracy,.36,label='Balanced accuracy')
        ax.bar(x+.18,d.failure_recall,.36,label='Failure recall')
        ax.set(xticks=x,xticklabels=['Majority','Logistic','Balanced LR','Balanced SVM'],
               ylim=(0,1),title=name.replace('_',' '))
        ax.tick_params(axis='x',rotation=20)
    axes[0].legend(); fig.tight_layout(); fig.savefig(out/'prediction_comparison.png',dpi=160); plt.close(fig)
    manifest={'seed':SEED,'folds':N_SPLITS,'python':platform.python_version(),
        'versions':{p:version(p) for p in ['numpy','pandas','scipy','scikit-learn','statsmodels','patsy','matplotlib']},
        'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'data').glob('*.csv'))}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    # Only aggregate results in console output. Never emit input rows, groups, predictions, or trained models.
    print("AUDIT_JSON "+json.dumps(audit))
    for name,frame in [('DESCRIPTIVE',stats),('ASSOCIATION',primary),('PREDICTION',metrics),('FOLD_COUNTS',split_counts)]:
        print(name+"_JSON "+frame.to_json(orient='records',double_precision=8))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs')
    run(parser.parse_args().output_dir)
