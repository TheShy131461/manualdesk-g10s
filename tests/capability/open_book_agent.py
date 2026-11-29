"""Fresh runs through the production agent; only the panel transport adds audit receipts."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from bench import HERE, ROOT, dump, seal, sha
from open_book import PDF, panel, load_cases
import providers


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=["deepseek-agent","minimind-agent"])
    parser.add_argument("--version",default="manual-reader-final")
    parser.add_argument("--out", type=Path,default=HERE/"results/reader-v2/final/combined")
    parser.add_argument("--reuse-panel", type=Path, help="Recorded single-turn panel responses indexed by exact prompt SHA-256")
    parser.add_argument("--cases", type=Path, default=HERE/"combined_v2.json")
    parser.add_argument("--from-snapshot", action="store_true", help="Run the archived stone package after verifying its files")
    args=parser.parse_args()
    cache=json.loads(args.reuse_panel.read_text("utf8")) if args.reuse_panel else {}
    arm=args.arm
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    snapshot=HERE/"versions"/args.version
    manifest=json.loads((snapshot/"files.json").read_text("utf8"))
    if args.from_snapshot:
        assert all(sha(snapshot/path)==digest for path,digest in manifest.items())
        sys.path.insert(0,str(snapshot))
    else:
        assert all(sha(ROOT/path)==digest for path,digest in manifest.items() if path!="stone/__init__.py")
    from stone.agent import Assistant
    if args.from_snapshot:
        assert Path(sys.modules["stone.agent"].__file__).is_relative_to(snapshot)
    assert seal()==json.loads((HERE/"seal.json").read_text("utf8"))
    instance=Assistant()
    provenance=dict(code=manifest,providers=sha(ROOT/"providers.py"),archive=instance.search.info["version"],
                    pdf_sha256=sha(PDF),benchmark=seal())
    if args.cases != HERE/"holdout.json":
        provenance["cases_sha256"]=sha(args.cases)
    record=out/(arm+"-version.json")
    if record.exists():
        assert provenance==json.loads(record.read_text("utf8"))
    else:
        dump(record,provenance)
    backend=providers.LOCAL if arm.startswith("minimind") else providers.PANEL
    output=out/(arm+".jsonl")
    previous={(r["id"],r["n"]):r for r in (json.loads(l) for l in output.read_text("utf8").splitlines())} if output.exists() else {}
    if backend==providers.LOCAL:
        providers.ensure_local()
    for case in load_cases(args.cases):
        memory={}
        for i,t in enumerate(case["turns"],1):
            key=(case["id"],i)
            if key in previous:
                memory=previous[key]["memory"]
                continue
            stem=f"{arm}-{case['id']}-{i}"
            transport={}
            failure=[]
            calls=[]
            def traced(prompt,question):
                digest=hashlib.sha256(prompt.encode("utf8")).hexdigest()
                if digest in cache:
                    r=cache[digest]
                    assert r["model"]=="deepseek-flash" and r["finish"]=="stop" and r["text"]
                    calls.append(dict(url=r["url"],reused=True,usage=r["usage"],prompt_sha256=digest))
                    transport.update(r, reused=True)
                    return r
                try:
                    r=panel(prompt,f"G10S Pro 手册问答 · {case['id']}.{i} · {question[:28]}",out/(stem+(f"-call{len(calls)+1}" if calls else "")+".json"))
                except RuntimeError as e:
                    failure.append(str(e))
                    raise
                calls.append(dict(url=r["url"],reused=False,usage=r["usage"],prompt_sha256=digest))
                transport.update(r,reused=False)
                return r
            providers.panel_answer=traced
            result=instance.ask(t["q"],backend,memory)
            memory=result["memory"]
            row=dict(id=case["id"],n=i,question=t["q"],**result,requests=calls,usage=transport.get("usage",{}),
                     reused=bool(transport.get("reused")),finish=transport.get("finish"),called=bool(transport) or bool(failure) or bool(result["raw"]))
            with output.open("a",encoding="utf8") as stream:
                stream.write(json.dumps(row,ensure_ascii=False)+"\n");stream.flush();os.fsync(stream.fileno())
            print(stem,result["note"],flush=True)
            if failure:
                raise RuntimeError(failure[0])


if __name__=="__main__":
    main()

