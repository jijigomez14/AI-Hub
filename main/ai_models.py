import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

_tokenizer = None
_model = None


def get_code_model():
    global _tokenizer, _model

    if _model is None:

        print("Loading Qwen Code Model...")

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True
        )

        if not torch.cuda.is_available():
            _model = _model.to("cpu")

        _model.eval()

        print("Qwen Loaded Successfully!")

    return _tokenizer, _model