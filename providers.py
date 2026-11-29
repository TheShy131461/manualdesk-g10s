"""One evidence prompt, interchangeable local, panel, or API generation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
LOCAL = "MiniMind · 本地"
PANEL = "DeepSeek · 协作面板"
API = "自定义 · 兼容 API"
LOCAL_URL = "http://127.0.0.1:18771/v1"
PANEL_SYSTEM = "你是协作助手。请完成用户提供的任务，清楚说明依据和不确定性。不要声称已经执行未执行的操作。"

def make_prompt(question, hits):
    evidence = "\n\n".join(f"[{i}] {h['product']}，PDF 第 {h['page']} 页\n{h['title']}\n{h['text']}" for i,h in enumerate(hits,1))
    return ("请用简体中文直接回答下面的产品使用问题，只采用资料中与该问题有关的信息。"
            "操作题按顺序列步骤，保留必要的限制。没有依据就回答“手册未说明”。\n\n"
            f"问题：{question}\n\n手册资料：\n{evidence}")

def api_json(url, body=None, key="", timeout=120):
    headers = {"Content-Type":"application/json"}
    if key:
        headers["Authorization"] = "Bearer "+key
    req = Request(url, data=json.dumps(body,ensure_ascii=False).encode() if body is not None else None, headers=headers)
    try:
        with urlopen(req,timeout=timeout) as resp:
            return json.load(resp)
    except HTTPError as exc:
        raise RuntimeError(f"模型服务返回 HTTP {exc.code}，请核对模型名、额度和服务配置。") from None
    except (TimeoutError,URLError):
        raise RuntimeError("模型服务未连接或响应超时，请检查服务和网络。") from None

def ensure_local():
    def probe():
        return "minimind-3" in [m["id"] for m in api_json(LOCAL_URL+"/models",timeout=2)["data"]]
    try:
        if probe():
            return
        raise ValueError("18771 端口由其他模型占用。")
    except RuntimeError:
        pass
    binary = ROOT/"bin/llama-server.exe"
    weights = ROOT/"models/minimind-3.q8.gguf"
    if not binary.exists() or not weights.exists():
        raise RuntimeError("请先运行 prepare_models.py，准备 MiniMind 权重和推理程序。")
    with (ROOT/"work/model-start.log").open("a",encoding="utf8") as log:
        proc = subprocess.Popen([str(binary),"-m",str(weights),"--alias","minimind-3",
                                 "--host","127.0.0.1","--port","18771","-c","3072","-t","4","-np","1"],
                                cwd=ROOT,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(80):
        time.sleep(.25)
        try:
            if probe():
                return
        except RuntimeError:
            pass
        if proc.poll() is not None:
            break
    raise RuntimeError("MiniMind 启动失败，请查看 work/model-start.log。")

def panel_answer(prompt, question):
    helper = Path(os.getenv("DEEPSEEK_PANEL_HELPER", str(Path.home()/".codex/skills/deepseek-collaboration/scripts/deepseek.py")))
    if not helper.is_file():
        raise RuntimeError("此电脑未安装 DeepSeek 协作面板，请选择其他后端或配置 DEEPSEEK_PANEL_HELPER。")
    path = None
    try:
        with tempfile.NamedTemporaryFile(dir=ROOT/"work",mode="w",encoding="utf8",suffix=".txt",delete=False) as f:
            f.write(prompt)
            path = Path(f.name)
        result = subprocess.run([sys.executable,"-X","utf8",str(helper),"submit","--task-file",str(path),
                                 "--title","手册问答 · "+question[:35],"--wait"],capture_output=True,
                                encoding="utf8",timeout=360,creationflags=subprocess.CREATE_NO_WINDOW)
        lines = result.stdout.strip().splitlines()
        if result.returncode or len(lines)<2:
            error = (lines[-1] if lines else result.stderr.strip())[:400]
            raise RuntimeError("面板调用未成功，请在协作面板查看状态。"+(error if not error.startswith("{") else ""))
        receipt, task = json.loads(lines[0]),json.loads(lines[-1])
        if not task.get("answer"):
            raise RuntimeError("面板没有返回正文，请检查聊天记录。")
        return {"text":task["answer"],"model":task["model"],"url":receipt["url"],"finish":task.get("finish_reason")}
    finally:
        if path:
            path.unlink(missing_ok=True)

def generate(backend, prompt, question):
    if backend == PANEL:
        return panel_answer(prompt, question)
    if backend == LOCAL:
        ensure_local()
        base, model, key = LOCAL_URL, "minimind-3", ""
    elif backend == API:
        base = os.getenv("MANUAL_API_BASE","").rstrip("/")
        model, key = os.getenv("MANUAL_API_MODEL",""),os.getenv("MANUAL_API_KEY","")
        if not model or urlparse(base).scheme not in ("http","https"):
            raise ValueError("请先设置 MANUAL_API_BASE 和 MANUAL_API_MODEL，按需设置 MANUAL_API_KEY，再重启界面。")
        if urlparse(base).hostname == "api.deepseek.com":
            raise ValueError("本机 DeepSeek 请使用“DeepSeek · 协作面板”，以便保留完整可见记录。")
    else:
        raise ValueError("未知模型后端。")
    body = {"model":model,"messages":[{"role":"system","content":PANEL_SYSTEM},{"role":"user","content":prompt}]}
    if backend == LOCAL:
        body.update(temperature=0, max_tokens=320, chat_template_kwargs={"enable_thinking":False})
    response = api_json(base+"/chat/completions",body,key)
    choice = response["choices"][0]
    answer = (choice["message"].get("content") or "").strip()
    if not answer:
        raise RuntimeError("模型没有返回正文。")
    return {"text":answer,"model":response.get("model",model),"finish":choice.get("finish_reason"),"url":""}

def select_evidence(backend, prompt, question, codes, *, single=False):
    """Choose among the same evidence IDs on all transports."""
    if backend != LOCAL:
        return generate(backend, prompt, question)
    ensure_local()
    # The small model can select a valid option without learning the wire format.
    alternatives = " | ".join(json.dumps(code) for code in codes)
    root = 'code' if single else 'code ("," code)*'
    grammar = 'root ::= ' + root + '\ncode ::= ' + alternatives
    response = api_json(LOCAL_URL+"/chat/completions", dict(
        model="minimind-3", temperature=0, max_tokens=48, grammar=grammar,
        chat_template_kwargs={"enable_thinking":False},
        messages=[dict(role="system",content=PANEL_SYSTEM),dict(role="user",content=prompt)]))
    choice = response["choices"][0]
    return dict(text=choice["message"].get("content") or "", finish=choice.get("finish_reason"),
                model="MiniMind-3", url="")
