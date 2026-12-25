# Local MLflow tracking

Use PowerShell at the repository root. The project keeps the SQLite database and model bundles under `.tools/mlflow`. No AWS account, external tracking server or API key is required. The local file URIs are specific to this checkout. Keep the database and artifacts together.

## Setup and import

The runtime inherits rag_llm packages. Run the first two commands once, after the project dependencies have been installed. Import needs the local models and reports from steps 31–34, including the six sweep trial folders.

```powershell
& "$HOME\miniconda3\envs\rag_llm\python.exe" -B -m venv --without-pip --system-site-packages .tools/mlflow-runtime
& ".\.tools\mlflow-runtime\Scripts\python.exe" -B -m pip install --no-cache-dir mlflow==3.19.0
& ".\.tools\mlflow-runtime\Scripts\python.exe" -B -m evaluation.track_reranker
.\evaluation\start_mlflow.ps1
```

Open [MLflow](http://127.0.0.1:5000/) and select **QASPER Reranker**. Use Ctrl+C to stop a foreground server. Training runs independently of the UI. On Windows the MLflow background job backend is unavailable.

## Interpreting the runs

Nine runs represent one pretrained evaluation, one initial fine-tune, six actual sweep trials and one early-stop run. The sweep reused the first fine-tune and evaluated multiple epochs within one trial. Historical timestamps reflect import time. Original timings are metrics where available. Reimport skips completed runs with the same name and report digest.

Use **selected_ndcg_at_5**, **selected_mrr_at_5**, **selected_hit_at_5** and **selected_recall_at_5** to compare exported checkpoints. The plain metrics show the last epoch and carry the full history, including the non-improving epoch. Check train_loss and dev_loss for learning curves. The pretrained run only has validation data.

## Future runs

Use the local runtime with the same CUDA overlay as step 32. Choose a new output directory. These commands trigger training.

```powershell
$env:PYTHONPATH = (Resolve-Path .tools/torch-cu118).Path
& ".\.tools\mlflow-runtime\Scripts\python.exe" -B -m evaluation.early_stopping --device cuda --output evaluation/datasets/qasper/training/next-run --mlflow
```

The optional --mlflow flag also works with evaluation.finetune_reranker and evaluation.tune_reranker. Logging happens after export verification, including each completed epoch. For a paused job supply the flag when resuming. To retry logging a finished fine-tune or early-stop run without training, pass its output directory to `python -m evaluation.track_reranker --output DIRECTORY` in the tracking environment.

## Registry

**DocumentQA-CrossEncoder** has aliases pretrained, first-tune, tuned and early-stop. Each version packages local Hugging Face weights and tokenizer as an MLflow PyFunc model. It takes query and passage strings and returns one raw relevance logit per row. Use the local MLflow environment for inference.

```python
from evaluation.track_reranker import connect
connect()
import mlflow
import pandas as pd
model = mlflow.pyfunc.load_model("models:/DocumentQA-CrossEncoder@early-stop")
scores = model.predict(pd.DataFrame([{"query": "Where is Paris?", "passage": "Paris is in France."}]))
```

Registration does not change FastAPI defaults. Checkpoint optimizer state remains in the original local training directory.
