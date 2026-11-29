"""Retest with one full manual and one batched completion per open-book backend."""
import argparse
from contextlib import contextmanager
import json
import subprocess
import sys
import time
from pathlib import Path

import pymupdf
from bench import HERE, ROOT, dump, seal, sha

sys.path.insert(0, str(ROOT))
import providers

OUT = HERE / "results/open-book"
PDF = next((ROOT / "manuals").glob("*G10S*"))
HELPER = Path.home() / ".codex/skills/deepseek-collaboration/scripts/deepseek.py"
LOCAL_PORT = 18772
LOCAL_BASE = f"http://127.0.0.1:{LOCAL_PORT}"
MODEL = "deepseek-flash"


def load_cases(path):
    frozen=json.loads((HERE/"combined_v2.seal.json").read_text("utf8"))
    if path.resolve().parent==HERE.resolve() and path.name in frozen:
        if sha(path)!=frozen[path.name]:
            raise ValueError("题库指纹与已冻结版本不一致")
    return json.loads(path.read_text("utf8"))


def panel(prompt, title, archive):
    prompt_file = ROOT / "work" / (archive.stem + "-request.txt")
    prompt_file.write_text(prompt, encoding="utf8")
    receipt_file = archive.with_suffix(".receipt.json")
    if receipt_file.exists():
        raise RuntimeError(f"Existing receipt; reconcile in panel before resubmission: {receipt_file}")
    cmd = [sys.executable, "-X", "utf8", str(HELPER), "submit", "--model", MODEL,
           "--title", title, "--task-file", str(prompt_file), "--wait"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf8", creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        first = proc.stdout.readline().strip()
        if not first.startswith("{"):
            raise RuntimeError(first[:350])
        receipt = json.loads(first)
        if "id" not in receipt:
            raise RuntimeError(str(receipt.get("error", "No task id")))
        dump(receipt_file, receipt)
        print("submitted", archive.stem, receipt["url"], flush=True)
        final = proc.stdout.read().strip()
        if not final or not final.startswith("{"):
            raise RuntimeError(final[:350] or "No final panel status")
        task = json.loads(final)
        if proc.wait() or task["status"] != "done":
            raise RuntimeError(task.get("error") or task["status"])
        assert task["model"] == MODEL
        return dict(text=task["answer"], usage=task.get("usage", {}), finish=task.get("finish_reason"),
                    model=MODEL, url=receipt["url"])


def batch(cases):
    with pymupdf.open(PDF) as doc:
        pages = [p.get_text() for p in doc]
    assert len(pages) == 25 and all(t.strip() for t in pages)
    original = "\n".join(f"【PDF 第 {i} 页】\n{page}" for i, page in enumerate(pages, 1))
    questions = "\n".join(f"{case['id']}.{i} {t['q']}" for case in cases for i,t in enumerate(case["turns"],1))
    return ("请依据下面这份原始说明书，用简体中文依次回答文末每一道用户问题。"
            "每个编号单独一段，以原编号开头。有手册依据时，在回答末尾用 [数字] 标注 PDF 页序（封面为第 1 页，可列多个）；"
            "资料不足就说明，问题需要澄清时可以提问。同场景按轮次对话，每轮只依据当时已给的信息；不同场景独立。"
            "请简洁作答，不复述题目。\n\n" + original + "\n\n用户问题\n" + questions)


@contextmanager
def local_server():
    with (ROOT/"work/minimind-open-book-server.log").open("w", encoding="utf8") as log:
        proc = subprocess.Popen([str(ROOT/"bin/llama-server.exe"), "-m", str(ROOT/"models/minimind-3.q8.gguf"),
                                 "--alias", "minimind-3", "--host", "127.0.0.1", "--port", str(LOCAL_PORT),
                                 "-c", "24576", "-np", "1", "-t", "4",
                                 "--rope-scaling", "yarn", "--rope-scale", "16", "--yarn-orig-ctx", "2048",
                                 "--yarn-beta-fast", "32", "--yarn-beta-slow", "1", "--yarn-attn-factor", "1"],cwd=ROOT,
                                stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(90):
                if proc.poll() is not None:
                    raise RuntimeError("Private long-context server failed to start")
                try:
                    models = providers.api_json(LOCAL_BASE+"/v1/models", timeout=2)
                    break
                except RuntimeError:
                    time.sleep(.5)
            else:
                raise RuntimeError("Server did not become ready")
            meta = models["data"][0]["meta"]
            assert meta["n_ctx"] == 24576 and meta["n_ctx_train"] >= meta["n_ctx"]
            yield meta
        finally:
            proc.terminate()
            proc.wait()


def local_completion(messages, limit, meta):
    result = providers.api_json(LOCAL_BASE+"/v1/chat/completions",
        dict(model="minimind-3", messages=messages, temperature=0, max_tokens=limit,
             chat_template_kwargs={"enable_thinking":False}), timeout=240)
    usage = result["usage"]
    assert 11500 < usage["prompt_tokens"] < meta["n_ctx"]-limit
    choice = result["choices"][0]
    return dict(text=choice["message"]["content"] or "",usage=usage,finish=choice["finish_reason"],
                model="MiniMind-3 Q8",context=meta["n_ctx"],rope="YaRN 16 / original 2048",url="")


def local_book(prompt):
    with local_server() as meta:
        messages = [dict(role="system",content=providers.PANEL_SYSTEM),dict(role="user",content=prompt)]
        return local_completion(messages,5000,meta)


def local_turns(cases, target):
    # Same raw source, no search, knowledge cards, page selection or answer hints.
    doc=batch(cases).split("【PDF 第 1 页】",1)[1].rsplit("\n\n用户问题\n",1)[0]
    instruction="请依据下面的说明书回答用户问题。有依据时请用 [页码] 标明 PDF 页序，手册没写就说明。\n\n"
    with local_server() as meta:
        for case in cases:
            history=[dict(role="system",content=providers.PANEL_SYSTEM)]
            for i,t in enumerate(case["turns"],1):
                prefix=instruction+"【PDF 第 1 页】"+doc+"\n\n" if i==1 else ""
                history.append(dict(role="user",content=prefix+t["q"]))
                r=local_completion(history,256,meta)
                history.append(dict(role="assistant",content=r["text"]))
                with target.open("a",encoding="utf8") as f:
                    f.write(json.dumps(dict(id=case["id"],n=i,question=t["q"],**r),ensure_ascii=False)+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("arm", choices=["deepseek-book","minimind-book","minimind-turns"])
    parser.add_argument("--out", type=Path, default=HERE/"results/reader-v2/final/combined")
    parser.add_argument("--cases", type=Path, default=HERE/"combined_v2.json")
    args=parser.parse_args()
    arm=args.arm
    out=args.out
    assert seal()==json.loads((HERE/"seal.json").read_text("utf8"))
    out.mkdir(parents=True,exist_ok=True)
    target=out/(arm+(".jsonl" if arm=="minimind-turns" else ".json"))
    if target.exists():
        raise RuntimeError("Existing run, refusing to overwrite")
    cases=load_cases(args.cases)
    if arm=="minimind-turns":
        local_turns(cases,target)
        return
    prompt=batch(cases)
    assert len(prompt)<=16000
    (out/"open-book-prompt.txt").write_text(prompt,encoding="utf8")
    start=time.monotonic()
    result=panel(prompt,f"G10S Pro 开卷 · {args.cases.stem} · 全部 {sum(len(c['turns']) for c in cases)} 轮",target) if arm=="deepseek-book" else local_book(prompt)
    dump(target,dict(**result,seconds=round(time.monotonic()-start,2),pdf_sha256=sha(PDF),
                     prompt_sha256=sha(out/"open-book-prompt.txt")))
    print(arm,result["finish"],result["usage"],flush=True)


if __name__=="__main__":
    main()

