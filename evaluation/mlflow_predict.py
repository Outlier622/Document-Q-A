"""MLflow model from code. The model bundle contains only local HF assets."""
import mlflow


class Reranker(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = context.artifacts["encoder"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True).eval()

    def predict(self, context, model_input, params=None):
        import torch

        scores = []
        for start in range(0, len(model_input), 10):
            batch = model_input.iloc[start:start+10]
            features = self.tokenizer(batch["query"].tolist(), batch["passage"].tolist(),
                                      truncation=True, max_length=512, padding=True,
                                      return_tensors="pt")
            with torch.inference_mode():
                scores.extend(self.model(**features).logits[:, 0].tolist())
        return scores


mlflow.models.set_model(Reranker())
