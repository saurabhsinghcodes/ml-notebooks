from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import sys; sys.path.append("..")
from utils.preprocessing import prepare_splits
from utils.evaluation import compare

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = prepare_splits(X, y)
models = {
    "SVM": SVC().fit(Xtr, ytr),
    "RF": RandomForestClassifier(n_estimators=100).fit(Xtr, ytr),
    "XGB": XGBClassifier(n_estimators=100, eval_metric="logloss").fit(Xtr, ytr),
}
for n, m in compare(models, Xte, yte).items():
    print(f"{n}: {m}")
# cross-validation
