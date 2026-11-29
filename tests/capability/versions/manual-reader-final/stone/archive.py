"""Build an immutable, versioned archive of the reviewed single-manual layout."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from functools import lru_cache
import numpy as np
import pymupdf
from knowledge import Encoder, MANUALS, DATA

HERE = Path(__file__).resolve().parent
PDF = MANUALS / "石头_G10S_Pro.pdf"
STORE = DATA / "g10s"
PRODUCT = "石头 G10S Pro"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def dump(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")

def extract_page(page):
    rect=page.rect
    lines=[]
    for block in page.get_text("dict",flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]:
        for line in block.get("lines",[]):
            text="".join(s["text"] for s in line["spans"]).strip()
            if text:
                x,y,r,b=line["bbox"]
                lines.append(dict(text=text,rect=[round(x/rect.width*100,3),round(y/rect.height*100,3),
                                                  round(r/rect.width*100,3),round(b/rect.height*100,3)]))
    return lines

def passage(lines,region,faq=False):
    _,x,y,right,bottom=region
    selected=[v for v in lines if x<=v["rect"][0]<right and y<=v["rect"][1]<bottom]
    if faq:
        selected=[v for v in selected if v["rect"][0]>=29]
    groups=[]
    for line in sorted(selected,key=lambda a:a["rect"][1]):
        if not groups or line["rect"][1]-groups[-1][0]["rect"][1]>.85:
            groups.append([])
        groups[-1].append(line)
    return "\n".join("".join(v["text"] for v in sorted(group,key=lambda v:v["rect"][0])) for group in groups)

def paragraphs(raw):
    result=[]
    for line in raw.splitlines():
        line=line.strip()
        if not line:
            continue
        if result and not re.match(r"^(?:[•●]|[1-9]\s*[.、]|提示|注意)",line) and not re.search(r"[。；：:！？;]$",result[-1]) and len(result[-1])>9:
            result[-1]+=line
        else:
            result.append(line)
    return "\n".join(result).replace("•","·")

def build():
    layout=HERE/"layout.json"
    config=json.loads(layout.read_text("utf8"))
    source=digest(PDF)
    if source!=config["sha256"]:
        raise ValueError("手册版本发生变化，请复核版面标注后再建库。")
    from knowledge import ROOT
    facts_file=HERE/"facts.json"
    fingerprints=[source,digest(layout),digest(facts_file),digest(Path(__file__)),digest(ROOT/"models/bge/model.onnx"),digest(ROOT/"models/bge/tokenizer.json")]
    version=hashlib.sha256("|".join(fingerprints).encode()).hexdigest()[:16]
    folder=STORE/version
    STORE.mkdir(parents=True,exist_ok=True)
    if not folder.is_dir():
        temp=Path(tempfile.mkdtemp(prefix="build-",dir=STORE))
        try:
            with pymupdf.open(PDF) as doc:
                pages=[dict(pdf_page=i+1,lines=extract_page(p)) for i,p in enumerate(doc)]
            dump(temp/"pages.json",pages)
            cards=[]
            for spec in config["cards"]:
                pieces=[passage(pages[r[0]-1]["lines"],r) for r in spec["regions"]]
                if not any(pieces):
                    raise ValueError("空知识条目 "+spec["id"])
                text="\n".join(pieces)
                answer=spec["answer"]
                if not answer:
                    if spec["section"]=="故障排查" and spec["regions"][0][0] in (21,22):
                        r=spec["regions"][0]
                        answer=paragraphs(passage(pages[r[0]-1]["lines"],r,faq=True))
                    else:
                        answer=paragraphs(text)
                cards.append(dict(**{k:v for k,v in spec.items() if k!="answer"},answer=answer,raw=text,
                                  pages=list(dict.fromkeys(r[0] for r in spec["regions"]))))
            if len(cards)!=len({c["id"] for c in cards}):
                raise ValueError("条目标识重复")
            enc=Encoder()
            # Store independent title/alias and body representations. A long body
            # should not drown out the component name on short lookup questions.
            texts=[v for c in cards for v in (c["title"]+" "+c["keys"],c["title"]+"："+c["answer"])]
            vectors=np.vstack([enc.encode(texts[i:i+12]) for i in range(0,len(texts),12)])
            np.save(temp/"vectors.npy",vectors)
            dump(temp/"cards.json",cards)
            facets=json.loads(facts_file.read_text("utf8"))
            if set(facets)-{c["id"] for c in cards}:
                raise ValueError("规格字段缺少对应的知识条目")
            dump(temp/"facts.json",facets)
            dump(temp/"manifest.json",dict(version=version,source=PDF.name,sha256=source,pages=len(pages),cards=len(cards)))
            try:
                temp.rename(folder)
            except OSError:
                if not folder.is_dir(): raise
        finally:
            if temp.exists(): shutil.rmtree(temp)
    with tempfile.NamedTemporaryFile(dir=STORE,delete=False,mode="w",encoding="utf8") as f:
        f.write(version)
    os.replace(f.name,STORE/"CURRENT")
    return folder

@lru_cache(maxsize=512)
def crop(version,region):
    page,x,y,r,b=region
    target=STORE/version/"figures"/("-".join(map(str,region))+".png")
    if target.exists(): return str(target)
    target.parent.mkdir(exist_ok=True)
    with pymupdf.open(PDF) as doc:
        p=doc[page-1]; w,h=p.rect.width/100,p.rect.height/100
        rect=pymupdf.Rect(x*w,y*h,r*w,b*h)
        data=p.get_pixmap(matrix=pymupdf.Matrix(2.4,2.4),clip=rect,alpha=False).tobytes("png")
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
        f.write(data)
    os.replace(f.name,target)
    return str(target)

@lru_cache(maxsize=192)
def annotated_page(version,number,regions):
    key=hashlib.sha256(repr(regions).encode()).hexdigest()[:12]
    target=STORE/version/"figures"/f"page-{number}-{key}.png"
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        with pymupdf.open(PDF) as doc:
            page=doc[number-1]
            w,h=page.rect.width/100,page.rect.height/100
            for _,x,y,r,b in regions:
                page.draw_rect((w*x,h*y,w*r,h*b),color=(0,.47,.42),width=1.1,overlay=True)
            data=page.get_pixmap(matrix=pymupdf.Matrix(2.1,2.1),alpha=False).tobytes("png")
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
            f.write(data)
        os.replace(f.name,target)
    return str(target)

if __name__=="__main__":
    print(build())
