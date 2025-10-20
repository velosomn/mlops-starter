
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from joblib import dump
import yaml

with open("params.yaml") as f:
    params = yaml.safe_load(f)

df_tr = pd.read_csv("data/train.csv")
Xtr, ytr = df_tr.drop("target", axis=1), df_tr["target"]
df_te = pd.read_csv("data/test.csv")
Xte, yte = df_te.drop("target", axis=1), df_te["target"]

mlflow.set_experiment("fraud-mlops")
with mlflow.start_run():
    if params["model"]["type"] == "logreg":
        model = LogisticRegression(max_iter=params["model"]["max_iter"], n_jobs=-1)
    else:
        model = LogisticRegression(max_iter=1000, n_jobs=-1)

    model.fit(Xtr, ytr)
    preds = model.predict_proba(Xte)[:,1]
    auc = roc_auc_score(yte, preds)
    f1 = f1_score(yte, (preds>params["model"]["threshold"]).astype(int))

    mlflow.log_param("model", "logreg")
    mlflow.log_param("threshold", params["model"]["threshold"])
    mlflow.log_metric("auc", float(auc))
    mlflow.log_metric("f1", float(f1))

    dump(model, "models/model.joblib")
    mlflow.log_artifact("models/model.joblib")
    print({"auc": round(float(auc),3), "f1": round(float(f1),3)})
