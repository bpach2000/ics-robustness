"""
Prepare and clean the SWaT dataset:
Load SWaT_Dataset_Attack_v0.xlsx using pandas.
Verify the dataset contains 449,919 observations.
Remove unnecessary columns, including timestamps from the model inputs.
Convert labels: Normal = 0, Attack = 1.
Check for missing values, duplicates, and nonnumeric measurements.
Identify and remove the seven constant features reported in the paper.
Confirm that 44 features remain.

"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', help='Path to SWaT_Dataset_Attack_v0.xlsx')
    parser.add_argument('--output', default='processed_swat.csv')
    args = parser.parse_args()

    # Load excel file
    df = pd.read_excel(args.input, header=1, engine='openpyxl')
    df.columns = df.columns.astype(str).str.strip() # Remove extra space from the column names

    # Remove unnamed cols
    df = df.loc[:, ~df.columns.str.startswith('Unnamed:')]
    print('Raw shape:', df.shape)
    print('Columns:', df.columns.tolist())
    assert 'Normal/Attack' in df.columns, 'Missing expected label column'

    # Sanity check
    # Raw shape expected: (449919, 53)
    print('Raw shape:', df.shape)
    print('Columns:', df.columns.tolist())

    # Convert attack labels into numbers
    raw_labels = df['Normal/Attack'].astype(str).str.strip().str.lower()
    print('Original label counts:', raw_labels.value_counts(dropna=False).to_dict())
    assert raw_labels.isin(['normal', 'attack']).all(), 'Unexpected labels: investigate before proceeding'
    df['label'] = raw_labels.eq('attack').astype('int8')

    # Timestamp is metadata, never an anomaly-detection feature.
    ts_cols = [c for c in df if c.lower() == 'timestamp']
    for c in ts_cols:
        df['timestamp'] = pd.to_datetime(df[c].astype(str).str.strip(), dayfirst=True, errors='coerce')
        if df['timestamp'].isna().any():
            print('WARNING: unparsed timestamps:', int(df['timestamp'].isna().sum()))

    feature_cols = [c for c in df if c not in ('Normal/Attack', 'label', 'timestamp') and c not in ts_cols]
    X = df[feature_cols].apply(pd.to_numeric, errors='coerce')
    missing = X.isna().sum()
    print('Missing numeric values:', missing[missing > 0].to_dict())
    if missing.any():
        raise ValueError('Missing/non-numeric sensor values found; decide handling with mentor before dropping/imputing')

    constant = X.columns[X.nunique(dropna=False) <= 1].tolist()
    print('Constant columns:', constant)
    print('Retained features:', X.shape[1] - len(constant))
    X = X.drop(columns=constant)
    result = X.copy()
    result['label'] = df['label']
    if 'timestamp' in df:
        result.insert(0, 'timestamp', df['timestamp'])
    result.to_csv(args.output, index=False)
    print('Saved:', args.output, 'rows:', len(result), 'features:', X.shape[1])
    print('Label counts:', result['label'].value_counts().to_dict())
    if len(result) != 449919 or X.shape[1] != 44:
        print('NOTE: counts differ from paper; inspect preprocessing before continuing')

if __name__ == '__main__':
    main()
