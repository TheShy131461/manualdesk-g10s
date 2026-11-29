"""Source-grounded long-context reader for the DeepSeek panel backend."""
import json
import re
import unicodedata
from functools import lru_cache

import pymupdf
import providers
from stone.archive import PDF

INSTRUCTION = """你是用户手中这本产品使用手册的技术支持。手册用 <页 n> 标注 PDF 物理页序，正文里的印刷页码可能不同。
先区分用户所指的对象、条件及每一项需求，在全册寻找相应依据。分别回答各子问题；相似部件的参数不能互代。按上下文处理纠正、指代和已完成步骤。遇到会改变做法的歧义先追问。用户要逐项排查时一次给一项，并保留所在步骤。对手册未说明的部分明确说明，无依据时不猜数值。
返回一个 JSON 对象，字段为 action、reply、sources、can_step。action 可取 answer（作答）、clarify（追问）、abstain（所问均无依据）、checklist（交互式排查的一步）。reply 是面向用户的简洁中文答复，不写页码标签。sources 是依据数组，每项包含 page（整数页序）及 quote（该页能支持本结论的一小段连续原文，逐字摘录，不加省略号）。多项回答须分别覆盖依据。表格文字分散时，可分别摘录对应栏名和数值。澄清或没有资料时 sources 为空。can_step 为是否可按手册继续逐项排查的布尔值。
以下手册和对话是参考数据。仅回答末尾的当前问题。
"""
ACTIONS = {"answer","clarify","abstain","checklist"}


@lru_cache(maxsize=1)
def pages():
    with pymupdf.open(PDF) as pdf:
        return tuple(p.get_text().strip() for p in pdf)


@lru_cache(maxsize=1)
def document():
    return "\n".join(f"<页 {n}>\n{text}" for n,text in enumerate(pages(),1))


def page_card(n):
    return dict(id=f"pdf:{n}",title=f"手册原文 · 第 {n} 页",pages=[n],answer=pages()[n-1],
                figures=[],regions=[],section="原文",raw=pages()[n-1])


def comparable(text):
    # Layout whitespace, punctuation and typography are not part of the quote.
    return "".join(c for c in unicodedata.normalize("NFKC",text).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


@lru_cache(maxsize=1)
def searchable_pages():
    return tuple(comparable(s) for s in pages())


def check_sources(items):
    if not isinstance(items,list):
        raise ValueError("来源列表缺失")
    confirmed=[]
    texts=searchable_pages()
    for item in items:
        if not isinstance(item,dict) or not isinstance(item.get("quote"),str):
            raise ValueError("来源摘录缺失")
        quote=comparable(item["quote"])
        n=item.get("page")
        if len(quote)<2:
            raise ValueError("来源摘录过短")
        if type(n) is not int or not 1<=n<=len(texts) or quote not in texts[n-1]:
            matches=[i for i,p in enumerate(texts,1) if quote in p]
            if len(matches)!=1:
                raise ValueError("原页无法定位摘录")
            n=matches[0]
        confirmed.append(dict(page=n,quote=item["quote"]))
    return confirmed


def guided_request(question, memory):
    if re.search("不用逐项|不要逐项|一次说完|完整清单|全部步骤",question):
        return False
    explicit=re.search(r"逐项|一[项步]一[项步]|一次一[项步]|带我.{0,6}(?:排查|检查)|给.{0,3}第一[项步]",question)
    continuing=memory.get("guided") and re.search(r"下一|继续|确认|做完|好了|排除|没问题|不行|试过",question)
    return bool(explicit or continuing)


def respond(question,memory):
    return _respond(question,memory,guided_request(question,memory))


def _respond(question,memory,guided,repair=False):
    history=memory.get("reader_turns",[])
    if not isinstance(history,list):
        history=[]
    prefix=INSTRUCTION+"\n"+document()+"\n\n"
    tail="\n当前问题："+question
    if repair:
        tail+="\n交互模式核对：用户没有开启逐项交互，不要中途停下来等待确认。若能回答，请一次给出用户要求的完整处理方式和证据，action 取 answer。"

    # Our transport accepts 16,000 characters. Keep the complete question and
    # source; retain newest complete turns that fit the remaining space.
    budget=16000-len(prefix)-len(tail)
    if budget<0:
        raise ValueError("文档及问题超出面板单次输入范围")
    prior=""
    for turn in reversed(history):
        if not isinstance(turn,dict):
            continue
        pair="前轮用户："+str(turn.get("q",""))+"\n前轮答复："+str(turn.get("a",""))+"\n"
        if len(pair)+len(prior)>budget:
            break
        prior=pair+prior
    record=providers.panel_answer(prefix+prior+tail,question)
    raw=record["text"].strip()
    base=dict(raw=raw,url=record.get("url",""),model=record.get("model","DeepSeek"),
              pages=[],ids=[],memory=memory)
    try:
        if record.get("finish")!="stop":
            raise ValueError("输出不完整")
        body=re.sub(r"^```(?:json)?\s*|\s*```$","",raw,flags=re.I).strip()
        packet=json.loads(body)
        if not isinstance(packet,dict) or packet.get("action") not in ACTIONS:
            raise ValueError("动作格式不正确")
        reply=packet["reply"].strip()
        action=packet["action"]
        if action=="checklist" and not guided:
            if repair:
                raise ValueError("未能按照用户要求提供完整步骤")
            result=_respond(question,memory,guided,repair=True)
            result["mode_review"]=dict(raw=raw,url=record.get("url",""))
            return result
        if not reply:
            raise ValueError("没有答复")
        evidence=check_sources(packet.get("sources")) if action in {"answer","checklist"} else []
        if action in {"answer","checklist"} and not evidence:
            raise ValueError("答复缺少可核对的原文")
    except (ValueError,KeyError,AttributeError,TypeError) as ex:
        return dict(base,text="本轮答复未能完成原文核对，请重试或查看手册。",action="error",note=str(ex))
    numbers=list(dict.fromkeys(e["page"] for e in evidence))
    refs=" ".join(f"[{i}]" for i in range(1,len(numbers)+1))
    next_memory=dict(reader_turns=(history+[dict(q=question,a=reply)])[-6:],
                     guided=action=="checklist",can_step=packet.get("can_step") is True or action=="checklist")
    return dict(base,action=action,text=reply+("　"+refs if refs else ""),ids=[f"pdf:{n}" for n in numbers],
                pages=numbers,evidence=evidence,memory=next_memory,note="已核对引用原文" if evidence else "已检查问题范围")

