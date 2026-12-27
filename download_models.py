"""Downloads the two models the project needs into ./models (about 7 GB)."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["HF_HOME"] = os.path.join(ROOT, "models", "hf")
from huggingface_hub import snapshot_download

snapshot_download("Qwen/Qwen2.5-3B-Instruct", revision="aa8e72537993ba99e69dfaafa59ed015b17504d1")
snapshot_download("intfloat/multilingual-e5-small", revision="614241f622f53c4eeff9890bdc4f31cfecc418b3", local_dir=os.path.join(ROOT, "models", "emb", "e5s"),
                  allow_patterns=["*.json", "1_Pooling/*", "model.safetensors", "sentencepiece.bpe.model"], ignore_patterns=["onnx/*", "openvino/*"])
