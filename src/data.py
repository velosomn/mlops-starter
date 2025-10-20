
from sklearn.datasets import make_classification
import pandas as pd
import yaml

with open("params.yaml") as f:
    params = yaml.safe_load(f)

p = params["data"]
X, y = make_classification(
    n_samples=p["n_samples"],
    n_features=p["n_features"],
    n_informative=p["n_informative"],
    n_redundant=p["n_redundant"],
    random_state=p["random_state"],
)

cols = [f"f{i}" for i in range(p["n_features"])]
df = pd.DataFrame(X, columns=cols)
df["target"] = y
df.to_csv("data/raw.csv", index=False)
print("Saved data/raw.csv", df.shape)
