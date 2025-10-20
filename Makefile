
.PHONY: setup data prep train repro api test fmt

setup:
	pip install -r requirements.txt

data:
	python -m src.data

prep:
	python -m src.features

train:
	python -m src.train

repro:
	dvc repro

api:
	uvicorn src.serve:app --reload

test:
	pytest -q
