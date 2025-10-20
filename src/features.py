
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import yaml

with open("params.yaml") as f:
    params = yaml.safe_load(f)
p = params["data"]

df = pd.read_csv("data/raw.csv")
y = df["target"]
X = df.drop(columns=["target"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=p["test_size"], random_state=p["random_state"], stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

df_tr = pd.DataFrame(X_train_scaled, columns=X.columns)
df_tr["target"] = y_train.values
df_te = pd.DataFrame(X_test_scaled, columns=X.columns)
df_te["target"] = y_test.values

df_tr.to_csv("data/train.csv", index=False)
df_te.to_csv("data/test.csv", index=False)
print("Saved data/train.csv and data/test.csv")
