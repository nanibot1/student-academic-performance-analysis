"""Load unchanged public research data; never construct or export student identities."""
from pathlib import Path
import pandas as pd

LINK = ['school','sex','age','address','famsize','Pstatus','Medu','Fedu',
        'Mjob','Fjob','reason','nursery','internet']
COLUMNS = ['school','sex','age','address','famsize','Pstatus','Medu','Fedu','Mjob','Fjob',
           'reason','guardian','traveltime','studytime','failures','schoolsup','famsup',
           'paid','activities','nursery','higher','internet','romantic','famrel',
           'freetime','goout','Dalc','Walc','health','absences','G1','G2','G3']
ROOT = Path(__file__).resolve().parents[1]

def load_data(data_dir=ROOT / 'data'):
    frames = []
    for filename, subject, expected in [('student-mat.csv','Math',395),
                                        ('student-por.csv','Portuguese',649)]:
        frame = pd.read_csv(Path(data_dir) / filename)
        if list(frame.columns) != COLUMNS or len(frame) != expected:
            raise ValueError(f'Unexpected schema or record count: {filename}')
        if frame.isna().any().any() or frame.duplicated().any():
            raise ValueError(f'Unexpected missing values or duplicate rows: {filename}')
        for grade in ['G1','G2','G3']:
            if not frame[grade].between(0,20).all():
                raise ValueError('Invalid grade')
        for alcohol in ['Dalc','Walc']:
            if not frame[alcohol].between(1,5).all():
                raise ValueError('Invalid ordinal alcohol score')
        frames.append(frame.assign(subject=subject))
    data = pd.concat(frames, ignore_index=True)
    # Identical demographic signatures may refer to the same student or different
    # students. Group conservatively rather than treating them as verified IDs.
    data['group'] = data.groupby(LINK, sort=True, dropna=False).ngroup()
    data['fail'] = (data.G3 < 10).astype(int)
    return data

def audit_counts(data):
    counts = data.groupby(['group','subject']).size().unstack(fill_value=0)
    both = (counts.Math > 0) & (counts.Portuguese > 0)
    return {
        'course_records': int(len(data)),
        'proxy_groups': int(data.group.nunique()),
        'shared_signatures': int(both.sum()),
        'cross_subject_join_pairs': int((counts.Math * counts.Portuguese).sum()),
        'ambiguous_shared_signatures': int((both & ((counts.Math > 1) | (counts.Portuguese > 1))).sum()),
        'within_math_repeated_signatures': int((counts.Math > 1).sum()),
        'within_portuguese_repeated_signatures': int((counts.Portuguese > 1).sum()),
        'failures': int(data.fail.sum()),
        'zero_final_grades': int((data.G3 == 0).sum()),
        'math_records': int((data.subject == 'Math').sum()),
        'portuguese_records': int((data.subject == 'Portuguese').sum()),
    }
