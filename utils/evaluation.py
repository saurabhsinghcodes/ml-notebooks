from sklearn.metrics import accuracy_score, f1_score

def evaluate(model, X, y):
    p = model.predict(X)
    return {"acc": accuracy_score(y, p), "f1": f1_score(y, p, average="weighted")}

def compare(models, X, y):
    return {n: evaluate(m, X, y) for n, m in models.items()}
