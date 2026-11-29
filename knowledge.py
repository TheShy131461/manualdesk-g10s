"""Local PDF extraction, OCR, image citations and BGE/FAISS retrieval."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import uuid

import faiss
import numpy as np
import onnxruntime as ort
import pymupdf as pdf
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
MANUALS, DATA = ROOT / "manuals", ROOT / "data"
ALL = "全部产品"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

# Normalized regions measured on PDF p.11; retain separate illustrations for
# three operations printed together. Remaining pages use page-level citations.
STONE = [
    ("连接石头 App｜扫码绑定机器人", "1. 在应用商店搜索 Roborock 或扫描手册二维码，下载安装石头 APP。\n2. 打开石头 APP，点击“扫码连接”。\n3. 打开机器人上盖，扫描机身上的二维码。\n4. 根据 APP 提示添加机器人。\nWiFi 仅支持 2.4GHz，不支持 5GHz。", [.355,.123,.645,.403]),
    ("连接米家 App｜添加设备", "1. 在应用商店搜索“米家”或扫描手册二维码下载安装米家 APP。\n2. 打开米家 APP 首页，点击页面右上角“+”，根据提示添加设备。\nWiFi 仅支持 2.4GHz，不支持 5GHz。", [.355,.447,.648,.799]),
    ("清水箱加水与清洁液用量", "提出清水箱并打开上盖，可选加入四分之三盖（约15毫升）石头官方清洁液，再加入自来水，不超过 MAX 水位线。盖上上盖，扣紧卡扣并装回基座。请勿装入热水，可能造成水箱变形。", [.675,.481,.983,.787]),
    ("无线连接频段与等待超时", "WiFi 无线连接仅支持 2.4GHz 频段的网络，暂不支持 5GHz。机器人处于等待连接状态超过1小时后，将自动关闭 WiFi 功能。如需再次连接，请重置 WiFi 后联网。", None),
    ("开机与关机", "长按电源键开机，电源指示灯点亮后进入待命状态。长按电源键关机，本次扫拖结束。机器人在充电中无法关机。", None),
]

class Encoder:
    def __init__(self):
        path = ROOT/"models/bge"
        self.tok = Tokenizer.from_file(str(path/"tokenizer.json"))
        self.tok.enable_truncation(max_length=512)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path/"model.onnx"), options, providers=["CPUExecutionProvider"])

    def encode(self, texts):
        batch = self.tok.encode_batch(texts)
        feeds = {"input_ids": [b.ids for b in batch], "attention_mask": [b.attention_mask for b in batch],
                 "token_type_ids": [b.type_ids for b in batch]}
        inputs = {i.name: np.asarray(feeds[i.name], dtype=np.int64) for i in self.model.get_inputs()}
        embeddings = self.model.run(None, inputs)[0]
        cls = np.ascontiguousarray(embeddings[:,0,:] if embeddings.ndim == 3 else embeddings, dtype="float32")
        faiss.normalize_L2(cls)
        return cls

@lru_cache(maxsize=1)
def ocr_engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1)

def read_page(page, filename):
    blocks = [b[4].strip() for b in page.get_text("blocks", sort=False) if b[6] == 0]
    text = "\n".join(blocks)
    if len(re.findall(r"[\u3400-\u9fff]", text)) >= 25 and "ColorOS" not in filename:
        return text, "文字层"
    cache = ROOT/"work/ocr"/filename/f"{page.number+1}.txt"
    if cache.exists():
        return cache.read_text("utf8"), "OCR"
    pix = page.get_pixmap(matrix=pdf.Matrix(1.65,1.65), colorspace=pdf.csRGB, alpha=False)
    image = np.frombuffer(pix.samples, np.uint8).reshape(pix.height,pix.width,3)
    items, _ = ocr_engine()(image[:,:,::-1].copy())
    recognized = "\n".join(item[1] for item in (items or []) if float(item[2]) >= .48)
    if len(recognized.strip()) < len(text.strip()):
        recognized = text
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(recognized,encoding="utf8")
    return recognized, "OCR"

def chunks(text):
    lines = [re.sub(r"[ \t]+"," ",s.strip()) for s in text.splitlines()]
    lines = [s for s in lines if s and not re.fullmatch(r"\d{1,3}",s)]
    group = []
    for line in lines:
        for start in range(0,len(line),360):
            part = line[start:start+360]
            if group and len("".join(group))+len(part)>440:
                yield "\n".join(group)
                group = group[-1:] if len(group[-1]) < 85 else []
            group.append(part)
    if group:
        yield "\n".join(group)

def build():
    DATA.mkdir(exist_ok=True)
    manuals = sorted(MANUALS.glob("*.pdf"))
    if not manuals:
        raise RuntimeError("manuals 目录缺少 PDF")
    rows, stats = [], {}
    for path in manuals:
        with pdf.open(path) as doc:
            modes = Counter()
            for number,page in enumerate(doc,1):
                raw, mode = read_page(page,path.stem)
                modes[mode] += 1
                base = {"product":path.stem,"page":number,"method":mode}
                if path.stem.startswith("石头_G10S") and number == 11:
                    for title, body, box in STONE:
                        rows.append(dict(base,title=title,text=body,box=box,detail=True))
                else:
                    for chunk in chunks(raw):
                        if len(chunk.strip()) >= 12:
                            rows.append(dict(base,title=chunk.splitlines()[0][:54],text=chunk,box=None,detail=False))
            stats[path.stem] = dict(pages=len(doc),ocr=modes["OCR"])
            print(path.stem, stats[path.stem], flush=True)
    print("Embedding",len(rows),"chunks",flush=True)
    enc = Encoder()
    index = None
    for i in range(0,len(rows),12):
        vectors = enc.encode([r["title"]+"\n"+r["text"] for r in rows[i:i+12]])
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
    # Atomically publish the manifest only after both files have been written.
    version = uuid.uuid4().hex[:12]
    (DATA/f"{version}.json").write_text(json.dumps(rows,ensure_ascii=False), encoding="utf8")
    faiss.write_index(index,str(DATA/f"{version}.faiss"))
    tmp = DATA/f"{version}.tmp"
    tmp.write_text(json.dumps(dict(version=version,stats=stats,count=len(rows)),ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(DATA/"manifest.json")

def grams(text):
    text = re.sub(r"[^a-z0-9\u3400-\u9fff]","",text.lower())
    return {text[i:i+2] for i in range(len(text)-1)}

class Library:
    def __init__(self):
        self.info = json.loads((DATA/"manifest.json").read_text("utf8"))
        version = self.info["version"]
        self.rows = json.loads((DATA/f"{version}.json").read_text("utf8"))
        self.index = faiss.read_index(str(DATA/f"{version}.faiss"))
        self.enc = Encoder()
        self.lex = [grams(r["title"]+r["text"]) for r in self.rows]

    def search(self, query, product):
        text = query.lower().replace(" ","")
        if product == ALL:
            # Only apply an automatic model filter when the mention is unambiguous.
            products = list(self.info["stats"])
            mentioned = [p for p in products if any(x in text for x in aliases(p))]
            if len(mentioned) == 1:
                product = mentioned[0]
        vec = self.enc.encode([QUERY_PREFIX+query])
        sims, ids = self.index.search(vec,len(self.rows))
        q = grams(query)
        ranked = []
        for sim, idx in zip(sims[0],ids[0]):
            r = self.rows[idx]
            if product != ALL and r["product"] != product:
                continue
            overlap = len(q & self.lex[idx])/max(1,len(q))
            title_match = len(q & grams(r["title"]))/max(1,len(q))
            ranked.append((float(sim)+.32*overlap+.16*title_match,float(sim),overlap,r))
        ranked.sort(key=lambda item:item[0],reverse=True)
        if not ranked or ranked[0][1]<.46 or (ranked[0][2]<.055 and ranked[0][1]<.68):
            return []
        if ranked[0][3]["detail"] and not any(x in query for x in ("区别","分别","对比")):
            return [dict(ranked[0][3],score=round(ranked[0][1],3))]
        hits = []
        for score,sim,_,row in ranked:
            if score < ranked[0][0]-.155 or len(hits)>=3:
                break
            if row["product"] == ranked[0][3]["product"]:
                hits.append(dict(row,score=round(sim,3)))
        return hits

def aliases(product):
    parts = product.lower().replace(" ","").split("_")
    return [x for x in parts if len(x)>2 and x not in ("中文用户手册","中文用户指南","官方手册章节摘录","pro","ultra")] + [
        x for x in ("石头","米家","扫拖机器人") if product.startswith("石头")]

def illustration(row):
    if row["detail"] and not row["box"]:
        return None
    name = f"{row['product']}-{row['page']}-"+(str(row["box"][0]) if row["box"] else "page")+".png"
    target = DATA/"figures"/name
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        with pdf.open(MANUALS/(row["product"]+".pdf")) as doc:
            page = doc[row["page"]-1]
            rect = page.rect
            box = row["box"]
            clip = (pdf.Rect(box[0]*rect.width,box[1]*rect.height,box[2]*rect.width,box[3]*rect.height) if box else rect)
            page.get_pixmap(matrix=pdf.Matrix(1.8,1.8),clip=clip,alpha=False).save(target)
    return str(target)

if __name__ == "__main__":
    build()
