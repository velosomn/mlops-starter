
# fraud-mlops (thin slice)

Projeto inicial de MLOps com **DVC + MLflow + FastAPI**. Roda localmente, é reprodutível e testado.

## Stack
- Python 3.10+
- DVC (controle de dados)
- MLflow (rastreamento de experimentos)
- FastAPI + Uvicorn (inferência)
- PyTest (testes)
- Docker (opcional)

## Como rodar (passo a passo)

```bash
# 1) Clone ou descompacte o projeto e entre na pasta
cd fraud-mlops

# 2) Ambiente
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate
pip install -r requirements.txt

# 3) Git + DVC
git init
dvc init
dvc remote add -d localremote ./dvcstore
git add .
git commit -m "init thin-slice"

# 4) Executar o pipeline inteiro (gera dados, features, treina)
dvc repro

# 5) Ver métricas no MLflow (opcional)
mlflow ui  # abre em http://127.0.0.1:5000

# 6) Testes
pytest -q

# 7) API de inferência
uvicorn src.serve:app --reload  # http://127.0.0.1:8000/docs

# 8) Docker (opcional)
docker build -t fraud-mlops:dev .
docker run -p 8000:8000 fraud-mlops:dev
```

## Publicar no GitHub (usuário `velosomn`)

### Opção A — via GitHub CLI (gh)
```bash
gh repo create velosomn/fraud-mlops --public --source=. --remote=origin --push
```

### Opção B — via Git + site
```bash
git branch -M main
git remote add origin https://github.com/velosomn/fraud-mlops.git
git push -u origin main
# Crie o repositório no site antes, com o mesmo nome
```

## Estrutura
```
fraud-mlops/
 ├─ data/                # dados (fora do Git; DVC gerencia outs)
 ├─ models/              # artefatos de modelo (fora do Git)
 ├─ src/
 │   ├─ __init__.py
 │   ├─ data.py          # gera dataset sintético
 │   ├─ features.py      # split e padronização
 │   ├─ train.py         # treino + MLflow
 │   └─ serve.py         # API FastAPI
 ├─ tests/
 │   └─ test_pipeline.py
 ├─ dvc.yaml
 ├─ params.yaml          # hiperparâmetros simples
 ├─ requirements.txt
 ├─ Dockerfile
 ├─ Makefile
 ├─ .gitignore
 └─ README.md
```

## Fluxo de trabalho
- Edite hiperparâmetros em `params.yaml`.
- Rode `dvc repro` para reconstruir.
- Veja métricas no MLflow.
- Suba alterações para o GitHub.

Boa construção! 🚀
