import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def load_and_clean(path, target):
    df = pd.read_csv(path).dropna()
    X, y = df.drop(columns=[target]), df[target]
    if y.dtype == "object":
        y = LabelEncoder().fit_transform(y)
    return X, y

def prepare_splits(X, y, test=0.2, scale=True):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test, random_state=42, stratify=y)
    if scale:
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xte = sc.transform(Xte)
    return Xtr, Xte, ytr, yte
