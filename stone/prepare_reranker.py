"""Fetch the optional pinned local cross encoder."""
from concurrent.futures import ThreadPoolExecutor
from prepare_models import download
BASE="https://huggingface.co/Xenova/bge-reranker-base/resolve/280bcc27a84e0b898c251e06fddb25171bd9b101/"
if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as p:
        list(p.map(download,[(BASE+"onnx/model_quantized.onnx","models/reranker/model.onnx"),(BASE+"tokenizer.json","models/reranker/tokenizer.json")]))
