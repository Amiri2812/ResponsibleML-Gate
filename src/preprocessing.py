"""Prepare raw Adult Income features and independent data partitions."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import load_dataset

TARGET = 'class'
SENSITIVE = ['sex', 'race']


def prepare_data(df=None, random_state=42):
    df = (load_dataset() if df is None else df).copy()
    df = df.replace(r'^\s*\?\s*$', pd.NA, regex=True)
    # Keep the source row order reproducible; remove exact duplicates before splitting.
    df = df.drop_duplicates().reset_index(drop=True)
    labels = df[TARGET].astype(str).str.strip().str.rstrip('.')
    y = labels.map({'<=50K': 0, '>50K': 1})
    if y.isna().any() or df['sex'].isna().any():
        raise ValueError('Invalid target or missing sex attribute')
    y = y.astype(int)
    sensitive = df['sex'].astype(str).str.strip()
    X = df.drop(columns=[TARGET] + SENSITIVE)
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype(object).map(lambda x: x.strip() if isinstance(x, str) else x)
    X = X.where(X.notna(), float('nan'))
    # Stratify jointly to preserve the class distribution within each sensitive group.
    strata = sensitive + '_' + y.astype(str)
    train, rest = train_test_split(X.index, test_size=.40, random_state=random_state, stratify=strata)
    valid, test_recent = train_test_split(rest, test_size=.75, random_state=random_state, stratify=strata.loc[rest])
    test, recent = train_test_split(test_recent, test_size=1/3, random_state=random_state, stratify=strata.loc[test_recent])
    def part(idx):
        return X.loc[idx].copy(), y.loc[idx].copy(), sensitive.loc[idx].copy()
    X_train, y_train, s_train = part(train)
    X_val, y_val, s_val = part(valid)
    X_test, y_test, s_test = part(test)
    return dict(X_train=X_train, y_train=y_train, s_train=s_train,
                X_val=X_val, y_val=y_val, s_val=s_val,
                X_test=X_test, y_test=y_test, s_test=s_test,
                X_recent=X.loc[recent].copy())


def build_preprocessor(X_train):
    numeric = X_train.select_dtypes(include='number').columns.tolist()
    categorical = [c for c in X_train.columns if c not in numeric]
    return ColumnTransformer([
        ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')),
                              ('scaler', StandardScaler())]), numeric),
        ('categorical', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                                  ('encoder', OneHotEncoder(handle_unknown='ignore'))]), categorical),
    ])
