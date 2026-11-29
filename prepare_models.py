"""Download the pinned CPU inference runtime and public model files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
MM = "https://huggingface.co/jingyaogong/minimind-3-gguf/resolve/64f1758c2fecc37920ebdb635bad464636045db1/"
BGE = "https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/75c43b069aac4d136ba6bc1122f995fedcfd2781/"
RUNTIME = "https://github.com/ggml-org/llama.cpp/releases/download/b12844/llama-b12844-bin-win-cpu-x64.zip"

def download(item):
    url, relative = item
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return
    temp = path.with_suffix(path.suffix + ".part")
    with urlopen(Request(url, headers={"User-Agent": "ManualDesk/1"}), timeout=120) as src, temp.open("wb") as dst:
        shutil.copyfileobj(src, dst)
        if src.headers.get("Content-Length") and dst.tell() != int(src.headers["Content-Length"]):
            raise IOError(f"Incomplete download: {relative}")
    temp.replace(path)
    print("Downloaded", relative, flush=True)

if __name__ == "__main__":
    files = [(MM+"minimind-3.q8.gguf", "models/minimind-3.q8.gguf"),
             (BGE+"onnx/model_quantized.onnx", "models/bge/model.onnx"),
             (BGE+"tokenizer.json", "models/bge/tokenizer.json"),
             (RUNTIME, "work/llama.zip")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, files))
    with zipfile.ZipFile(ROOT/"work/llama.zip") as archive:
        for name in archive.namelist():
            dest = ROOT/"bin"/Path(name).name
            if dest.suffix.lower() == ".dll" or dest.name == "llama-server.exe" or "license" in dest.name.lower():
                dest.parent.mkdir(exist_ok=True)
                with archive.open(name) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
