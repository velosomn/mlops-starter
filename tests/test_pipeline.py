
import pandas as pd
import os

def test_data_shapes():
    assert os.path.exists("data/train.csv")
    assert os.path.exists("data/test.csv")
    tr = pd.read_csv("data/train.csv")
    te = pd.read_csv("data/test.csv")
    assert "target" in tr.columns and "target" in te.columns
    assert len(tr) > 100 and len(te) > 50
