"""Small-manual retrieval: semantic vectors plus BM25 over labels and manual text."""
from collections import Counter
from functools import lru_cache
import json, math, re, unicodedata
import numpy as np
from knowledge import Encoder, QUERY_PREFIX
from stone.archive import STORE, PDF, build, digest
from knowledge import ROOT
import onnxruntime as ort
from tokenizers import Tokenizer

def normalize(s):
    s=unicodedata.normalize("NFKC",s).lower()
    return re.sub(r"\s+","",s)

def tokens(s):
    pieces=re.findall(r"[a-z]+|\d+(?:\.\d+)?|[\u3400-\u9fff]+",normalize(s))
    return [t for p in pieces for t in ([p] if not re.match(r"[\u3400-\u9fff]",p) else [p[i:i+n] for n in (1,2) for i in range(len(p)-n+1)])]

def frequency_intent(q):
    return bool(re.search(r"(多久|隔多[长久]|几[周天个]|多长时间|频率|周期|寿命|几个月).{0,8}(清[理洗]|维护|换|保养)|(?:换|清理|保养).{0,8}(一次(?!性)|多久|周期|间隔)|(?:更换|保养|清理)(?:间隔|周期)",q))

def canonical(q):
    # Only equivalent product terminology; retain explicit negatives and numbers.
    for old,new in (("底座","基座"),("基站","基座"),("抹布","拖布"),("滚刷","软胶主刷"),
                    ("边上的小刷子","边刷"),("垃圾袋","尘袋"),("倒垃圾","集尘"),("毫安时","电池容量"),
                    ("充满电需要","充电时间"),("质保","保修"),("连不上","无法连接"),("风道被堵","风道堵塞"),
                    ("5g网络","5ghz网络"),("充不进去","无法充电"),("配不上","无法连接")):
        q=q.replace(old,new)
    if re.search("回(?:座|基座|充|去|来)", q) and re.search("垃圾|尘盒", q) and re.search("还在|没(?:吸|倒|清)|仍有|没有清空", q):
        q += " 没有自动集尘"
    return q

class Search:
    def __init__(self):
        current=STORE/"CURRENT"
        self.folder=STORE/current.read_text("utf8").strip() if current.exists() else build()
        self.info=json.loads((self.folder/"manifest.json").read_text("utf8"))
        if digest(PDF)!=self.info["sha256"]:
            raise ValueError("当前 PDF 与知识归档不一致，请核对手册版本。")
        self.cards=json.loads((self.folder/"cards.json").read_text("utf8"))
        self.by_id={c["id"]:c for c in self.cards}
        self.vec=np.load(self.folder/"vectors.npy").reshape(len(self.cards),2,-1)
        self.encoder=Encoder()
        self.freq=[]
        df=Counter()
        for c in self.cards:
            words=tokens(c["title"])*4+tokens(c["keys"])*3+tokens(c["answer"])
            count=Counter(words); self.freq.append(count); df.update(count.keys())
        self.idf={w:math.log(1+(len(self.cards)-n+.5)/(n+.5)) for w,n in df.items()}
        self.length=[sum(f.values()) for f in self.freq]
        self.mean=np.mean(self.length)
        self.pair_model=None
        model=ROOT/"models"/"reranker"
        if (model/"model.onnx").exists() and (model/"tokenizer.json").exists():
            self.pair_tok=Tokenizer.from_file(str(model/"tokenizer.json"))
            self.pair_tok.enable_truncation(max_length=240)
            self.pair_tok.enable_padding(pad_id=1,pad_token="<pad>")
            opts=ort.SessionOptions()
            opts.intra_op_num_threads=4
            opts.inter_op_num_threads=1
            self.pair_model=ort.InferenceSession(str(model/"model.onnx"),opts,providers=["CPUExecutionProvider"])

    def rerank(self,q,candidates):
        if not self.pair_model or len(candidates)<2 or candidates[0][1]-candidates[1][1]>.23:
            return candidates
        shortlist=candidates[:5]
        passages=[self.by_id[r[0]] for r in shortlist]
        batch=self.pair_tok.encode_batch([(q,c["title"]+"。"+c["answer"]) for c in passages])
        fields={"input_ids":[b.ids for b in batch],"attention_mask":[b.attention_mask for b in batch],
                "token_type_ids":[b.type_ids for b in batch]}
        feed={i.name:np.asarray(fields[i.name],dtype=np.int64) for i in self.pair_model.get_inputs()}
        logit=self.pair_model.run(None,feed)[0].reshape(-1)
        # Only the relative preference is used; keep the original acceptance
        # features for weak-evidence rejection when every candidate is poor.
        strength=np.tanh(logit/5)
        order=sorted(range(len(shortlist)),key=lambda i:shortlist[i][1]+.16*strength[i],reverse=True)
        return [shortlist[i] for i in order]+candidates[len(shortlist):]

    @lru_cache(maxsize=384)
    def rank(self,question):
        q=canonical(normalize(question))
        v=self.encoder.encode([QUERY_PREFIX+q])[0]
        sim=(self.vec @ v).max(axis=1)
        terms=set(tokens(q)); mass=sum(self.idf.get(t,2.6) for t in terms) or 1
        units=set(re.findall(r"\d+(?:\.\d+)?(?:ghz|mhz|mah|℃|pa|w)",q))
        items=[]
        for i,c in enumerate(self.cards):
            tf=self.freq[i]
            k=1.2*(.45+.55*self.length[i]/self.mean)
            bm=sum(self.idf[t]*tf[t]*(1+1.2)/(tf[t]+k) for t in terms if t in tf)/mass
            score=float(sim[i])+.38*bm
            if units:
                explicit=sum(t in normalize(c["answer"]) for t in units)/len(units)
                score+=.23*explicit
            if c["section"]=="保养周期":
                if frequency_intent(q):
                    score += .20
                elif re.search("步骤|怎么(?:拆|装|清|洗|换)|如何(?:拆|装|清|洗|换)|怎样(?:拆|装|清|洗|换)",q):
                    score -= .48
                else:
                    score -= .17
            items.append((c["id"],round(score,4),round(float(sim[i]),4),round(bm,4)))
        return tuple(self.rerank(q,sorted(items,key=lambda x:-x[1])))
