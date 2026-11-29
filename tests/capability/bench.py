"""Run one immutable benchmark split against a separately snapshotted application."""
import argparse
import hashlib
import importlib
import json
import math
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
def norm(s):
    return re.sub(r"\s+","",unicodedata.normalize("NFKC",s).lower()).translate(str.maketrans({"–":"-","—":"-","～":"~"}))
def grade(turn,r,by_id):
    text=norm(r["text"])
    facts=[bool(re.search(p,text)) for p in turn["facts"]]
    bad=[p for p in turn["bad"] if re.search(p,text)]
    correct=r["action"]==turn["action"]
    ids=r["ids"]; nums=[int(i) for i in re.findall(r"\[(\d+)\]",r["text"])]
    valid=all(1<=n<=len(ids) and ids[n-1] in by_id for n in nums)
    cited=set(p for n in nums if valid for p in by_id[ids[n-1]]["pages"])
    evidence=(sum(bool(cited.intersection(g)) for g in turn["pages"])/len(turn["pages"])
              if turn["pages"] and valid else float(not turn["pages"] and not ids and not nums))
    fractions=sum(facts)/len(facts)
    score=20+50*fractions+20*evidence+10 if correct and any(facts) and not bad else 0
    return dict(score=round(score,2),facts=facts,conflicts=bad,route_ok=correct,evidence=evidence,cited=sorted(cited))
def seal():
    return {p.name:sha(p) for p in (HERE/"PROTOCOL.md",HERE/"bench.py",HERE/"dev.json",HERE/"holdout.json")}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("version");ap.add_argument("split",choices=["dev","holdout"]);args=ap.parse_args()
    if seal()!=json.loads((HERE/"seal.json").read_text("utf8")): raise RuntimeError("Benchmark changed")
    snap=HERE/"versions"/args.version
    manifest=json.loads((snap/"files.json").read_text("utf8"))
    if any(sha(snap/p)!=value for p,value in manifest.items()): raise RuntimeError("Snapshot changed")
    # All production imports use this snapshot. The archive and model files
    # are shared and read-only; knowledge.ROOT remains the project directory.
    sys.path.insert(0,str(ROOT))
    import knowledge
    sys.path.insert(0,str(snap))
    module=importlib.import_module("stone.agent")
    if not Path(module.__file__).is_relative_to(snap): raise RuntimeError("Wrong agent module")
    agent=module.Assistant()
    from providers import ensure_local, LOCAL
    ensure_local()
    from stone.archive import PDF
    source=sha(PDF)
    if source!="496e857889db56f56672ecf065dd98125ecb1c025f573a21cabcdd20c3cf3ffa":raise RuntimeError("Wrong source")
    cases=json.loads((HERE/(args.split+".json")).read_text("utf8")); rows=[]; times=[]
    for c in cases:
        memory={}; turns=[]
        for t in c["turns"]:
            start=time.perf_counter()
            try:
                r=agent.ask(t["q"],LOCAL,memory)
            except Exception as ex:
                r=dict(text=str(ex),action="error",ids=[],memory={},note="exception")
            latency=round((time.perf_counter()-start)*1000,1);times.append(latency)
            memory=r["memory"]; g=grade(t,r,agent.search.by_id)
            turns.append(dict(question=t["q"],actual=r["action"],expected=t["action"],answer=r["text"],ids=r["ids"],note=r.get("note"),ms=latency,**g))
        rows.append(dict(id=c["id"],category=c["category"],score=statistics.mean(t["score"] for t in turns),turns=turns))
    cats={g:round(statistics.mean(r["score"] for r in rows if r["category"]==g),2) for g in sorted(set(r["category"] for r in rows))}
    turns=[t for r in rows for t in r["turns"]]
    summary=dict(score=round(statistics.mean(r["score"] for r in rows),2),categories=cats,scenarios=len(rows),turns=len(turns),
                 complete=sum(r["score"]==100 for r in rows), unsupported_answers=sum(t["actual"]=="answer" and t["expected"]=="abstain" for t in turns),
                 negative_turns=sum(t["expected"]=="abstain" for t in turns),errors=sum(t["actual"]=="error" for t in turns),
                 backend_failures=sum("模型调用失败" in (t["note"] or "") for t in turns),
                 p50_ms=round(statistics.median(times)),p95_ms=sorted(times)[math.ceil(.95*len(times))-1])
    output=HERE/"results"/f"{args.version}-{args.split}.json";output.parent.mkdir(exist_ok=True)
    dump(output,dict(version=args.version,split=args.split,model=LOCAL,archive=agent.search.info["version"],source_sha256=source,code=manifest,benchmark=seal(),summary=summary,rows=rows))
    print(summary)
if __name__=="__main__":main()
