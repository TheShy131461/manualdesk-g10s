"""Evidence routing and bounded, source-checked MiniMind synthesis for G10S Pro."""
import json, re, time
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from providers import LOCAL, PANEL, select_evidence
from stone import manual_reader
from stone.search import Search, canonical, normalize, frequency_intent
from stone.planning import requested_fields, subject_power, diagnostic_focus, dimensions, maintenance_parts, power_comparison, specification_card

class Turn(TypedDict,total=False):
    question:str
    backend:str
    memory:dict
    query:str
    action:str
    note:str
    selected:list
    result:dict
    missing:list

UNSUPPORTED = re.compile(r"天气|股价|股市|实时|今日售价|现在卖|多少钱|售价|分贝|(?:最大|峰值)?吸力.{0,8}(?:多少|pa|帕)|(?:续航|噪音|噪声).{0,10}(?:多久|分钟|分贝|多少)|最新.{0,8}(?:固件|版本)|固件.{0,8}(?:版本号|最新)|华为手表|g20|g30|g10smax|s8max|s8pro|电饭煲|路由器.{0,4}管理页面")
def clarification(q):
    if re.search(r"(?:配|绑|连接|添加|配对).{0,6}(?:app|手机软件|应用)|(?:手机软件|应用).{0,6}(?:配对|连接)",q) and not re.search("石头|米家|roborock|无法|失败|连不上",q):
        return "你使用石头（Roborock）App 还是米家 App？两者添加设备的入口不同。"
    if re.search("红[色]?灯|灯.{0,3}红",q) and not re.search("基座|充电座|主机|机身|电源灯|快闪|常亮|长亮",q):
        return "红灯亮在机器人机身，还是充电基座？是一直亮还是快速闪烁？"
    if re.search("连.{0,6}app|绑定.{0,5}(手机|app)|手机.{0,6}绑定",q) and not re.search("米家|石头app|石头的app|roborock|无法|失败",q):
        return "你使用的是石头（Roborock）App，还是米家 App？两个应用的添加入口不同。"
    if re.fullmatch(r"(怎么|如何|请问)?(重置|复位|重设)[呢吗？?。]*",q):
        return "你要重置 WiFi 重新配网，还是重置系统或恢复出厂设置？"
    return ""

def expand(q,memory):
    prev=memory.get("topic","")
    pending=memory.get("pending","")
    if pending and len(q)<=23 and not re.search("怎么|如何|多少钱|为什么",q):
        return pending.rstrip("？?。")+"，"+q
    if prev and len(q)<=30 and (re.search(r"^(那|它|这个|该部件|然后|还有|要是|左边|右边)",q) or frequency_intent(q)) and not re.search("主刷|边刷|拖布|滤网|尘袋|水箱|基座|主机|机器人|米家|石头",q):
        return prev+" "+q
    return q

def split_queries(q):
    parts=[p.strip() for p in re.split(r"[？?；;]|(?:另外|以及还想问|顺便问)",q) if p.strip()]
    if len(parts)==2 and re.match(r"^(?:我|还|那|具体|接着|然后|实际|到底|应该|要|需要|请问|怎么|如何)*(?:检查哪|看哪|如何确认|怎么确认|怎么判断|注意什么|做什么|怎么办|怎么操作|装到哪)",parts[1]):
        return [q]
    if len(parts)==2 and min(map(len,parts))>=5:
        return parts
    if re.search("和|与|分别|对比",q):
        if re.search("功率|多少瓦",q) and re.search("基站|基座|底座|集尘座",q) and re.search("主机|机器|扫地机",q):
            return ["基座集尘功率","机器人主机额定功率"]
        components=[p for p in ("主刷","边刷","拖布","尘袋","滤网","银离子抑菌模块") if p in canonical(q)]
        if len(components)==2 and frequency_intent(q):
            return [p+"多久清理更换" for p in components]
    return [q]

class Assistant:
    def __init__(self):
        self.search=Search()
        self.search.by_id.update((f"pdf:{n}",manual_reader.page_card(n)) for n in range(1,len(manual_reader.pages())+1))
        self.facts=json.loads((self.search.folder/"facts.json").read_text("utf8"))
        g=StateGraph(Turn)
        for name,fn in [("解析问题",self.plan),("检索与核对",self.retrieve),("依据作答",self.answer),("说明或追问",self.stop)]:
            g.add_node(name,fn)
        g.add_edge(START,"解析问题")
        g.add_conditional_edges("解析问题",lambda s:"检索与核对" if s["action"]=="search" else "说明或追问",["检索与核对","说明或追问"])
        g.add_conditional_edges("检索与核对",lambda s:"依据作答" if s["action"]=="answer" else "说明或追问",["依据作答","说明或追问"])
        for node in ("依据作答","说明或追问"): g.add_edge(node,END)
        self.graph=g.compile()

    def ask(self,q,backend=LOCAL,memory=None):
        q=q.strip()
        if not q or len(q)>1200: raise ValueError("请输入 1 至 1200 字的问题。")
        start=time.perf_counter()
        if backend == PANEL:
            result=manual_reader.respond(q,memory or {})
        else:
            result=self.graph.invoke(dict(question=q,backend=backend,memory=memory or {}))["result"]
        return dict(result,ms=round((time.perf_counter()-start)*1000))

    def plan(self,s):
        command=s["question"].strip("？?。 ")
        if "step" in s["memory"] and re.search("下一[条步个项]|继续(?:排查|检查)|检查过了|确认.{0,5}没问题",command):
            command="下一项"
        if command in ("逐项排查","下一项","已检查，继续","查看完整清单"):
            active=s["memory"].get("ids",[])
            if len(active)==1 and self.checklist(active[0]):
                return dict(query=s["question"],action="checklist",selected=active)
            return dict(query=command,action="clarify",note="请先描述故障现象，例如“基座红灯一直亮”，以便列出对应的排查清单。")
        q=diagnostic_focus(s["question"],s["memory"]) or expand(s["question"],s["memory"])
        clean=canonical(normalize(q))
        fields=requested_fields(q)
        missing=[f.label for f in fields if f.card is None]
        if missing and any(f.card for f in fields):
            return dict(query=q,action="search",missing=missing)
        if missing:
            return dict(query=q,action="abstain",note="这本手册未提供可核实的"+"、".join(missing)+"。")
        note=clarification(clean)
        if s["memory"].get("ids") and re.search(r"还是不行|都试过|仍未解决|仍然不行|还没解决",s["question"]):
            return dict(query="售后服务热线",action="search")
        if re.search(r"续航|(?:清水箱|净水箱|水箱|污水箱|尘盒|尘袋).{0,9}(?:容量|容积|多少升|能装几升)|(?:越障|门槛).{0,6}(?:高度|多高|厘米)|多少(?:分贝|帕斯卡)",clean):
            return dict(query=q,action="abstain",note="手册没有列出这项规格的可核对数值。可查到的参数包括主机重量、电池容量、额定功率和充电时间。")
        if re.search("wifi|网络|配网",clean) and re.search("重置|重设",clean) and re.search("哪个键|哪两个|哪颗|怎么重置|如何重置|什么键|怎么按",clean):
            return dict(query=q,action="abstain",note="手册 PDF 第 11、21 页提到重置 WiFi 后重新联网，但未列出具体按键组合。请按 App 的配网提示操作。")
        codes=re.findall(r"(?:错误|报错|故障码|错误代码|错误码)\s*[:：]?\s*(\d+)",clean)
        if any(n!="42" for n in codes):
            return dict(query=q,action="abstain",note="本册故障表没有列出这个编号。请核对机器的完整语音提示和 App 提示，再按对应现象排查。")
        if UNSUPPORTED.search(clean.replace("实时扫拖路线","扫拖路线").replace("实时视频","视频")):
            return dict(query=q,action="abstain",note="这本 G10S Pro 手册没有给出该问题所需的依据。")
        if note: return dict(query=q,action="clarify",note=note)
        return dict(query=q,action="search")

    def retrieve(self,s):
        selected=[]
        tasks=split_queries(s["query"])
        clean=canonical(normalize(s["query"]))
        spec = specification_card(clean)
        if spec:
            return dict(selected=[spec],action="answer")
        if frequency_intent(clean):
            parts = maintenance_parts(self.search.cards,clean)
            if parts:
                return dict(selected=parts,action="answer")
        # Use the parts listed in the manual itself for parallel maintenance lookups.
        if re.search("更换|换新|清理|保养",clean) and re.search("间隔|频率|多久|周期|各|分别",clean):
            parts=maintenance_parts(self.search.cards,clean)
            if len(parts)>=2:
                return dict(selected=parts,action="answer")
        if s.get("missing"):
            tasks=[f.label for f in requested_fields(s["query"]) if f.card]
        for q in tasks:
            fields=requested_fields(q)
            if fields and not re.search("为什么|异常|太慢|很慢|充不|故障|首次|十六|16小时|电量不足|第一次|前.{0,2}次",q):
                recognized=[]
                for f in fields:
                    if f.card=="power": recognized.extend(subject_power(s["query"] if len(tasks)==1 else q))
                    elif f.card: recognized.append(f.card)
                if recognized:
                    selected.extend(i for i in recognized if i not in selected)
                    continue
            ranking=self.search.rank(q)
            best,score,sim,lex=ranking[0]
            if sim<.48 or (lex<.12 and sim<.70) or score<.61:
                return dict(selected=[],action="abstain",note="未检索到足够相关的操作或参数。可以补充部件名称、指示灯状态或语音报错。")
            if best not in selected: selected.append(best)
        return dict(selected=selected,action="answer")

    def answer(self, s):
        cards = [self.search.by_id[key] for key in s["selected"]]
        return self.compose(s, cards)

    def evidence_choices(self, s, cards):
        """Offer complete, citable units. Never separate a procedure from its precautions."""
        primary_ids = [card["id"] for card in cards]
        clean = canonical(normalize(s["query"]))
        clean = re.split(r"别列|别把|不要报|不用解释|不要列|无需列", clean)[0]
        clean = re.sub(r"([左右])手边", r"\1侧", clean)
        clean += " " + " ".join(f.label for f in requested_fields(clean) if f.card not in (None, "power"))
        pool = list(cards)
        # A single semantic retrieval can confuse a symptom with a maintenance
        # instruction. Offer nearby alternatives only for a non-field lookup.
        if len(cards) == 1 and not requested_fields(s["query"]) and not s.get("missing"):
            ranking = self.search.rank(s["query"])
            if ranking[0][0] == primary_ids[0]:
                for key, score, sim, lex in ranking[1:5]:
                    if sim >= .48 and score >= .61 and score >= ranking[0][1] - .35:
                        pool.append(self.search.by_id[key])

        choices = {}
        default = []
        for card in pool:
            key = card["id"]
            facts = self.facts.get(key, [])
            explicit = [f for f in facts if re.search(f[1], clean)]
            # A whole-card option covers broad questions. For explicit fields,
            # bind all matching fields together, preserving conditions and units.
            if explicit:
                options = [("、".join(f[0] for f in explicit), "\n".join(f[2] for f in explicit))]
            else:
                options = [(card["title"], card["answer"])]
                options.extend((f[0], f[2]) for f in facts)
            for n, (label, answer) in enumerate(options):
                code = f"E{len(choices) + 1}"
                choices[code] = (key, label, answer)
                if n == 0 and key in primary_ids:
                    default.append(code)
        if specification_card(s["query"]):
            choices = {code:choices[code] for code in default}
        return choices, default

    def compose(self, s, cards):
        choices, default = self.evidence_choices(s, cards)
        selected = default
        raw = url = ""
        backend = s["backend"]
        note = "已按问题选定手册字段与适用条件"
        if len(choices) > len(default):
            options = "\n".join(f"{code} {label}：{body}" for code, (_,label,body) in choices.items())
            prompt = (
                "你负责从石头 G10S Pro 使用手册中选出能直接回答用户问题的依据。"
                "返回所需的证据编号，形如 E2 或 E2,E3，不附解释。区分故障原因与日常保养，"
                "结合用户所指对象和条件。问完整规格选整条，问个别参数选对应字段。"
                "单一问题选最贴切的一条；问题涉及多个对象时覆盖每个对象。"
                f"\n用户原话：{s['question']}\n结合上下文的问题：{s['query']}\n候选依据：\n{options}"
            )
            try:
                response = select_evidence(backend, prompt, s["question"], list(choices), single=len(cards)==1)
                raw = response["text"].strip()
                url = response.get("url", "")
                candidate = list(dict.fromkeys(re.findall(r"E[1-9]\d*", raw)))
                allowed_format = re.fullmatch(r"E[1-9]\d*(?:[\s,，、]+E[1-9]\d*)*[。.]?", raw)
                if response.get("finish") == "stop" and allowed_format and all(c in choices for c in candidate):
                    selected_ids = {choices[c][0] for c in candidate}
                    primary_ids = {c["id"] for c in cards}
                    complete = selected_ids == primary_ids if len(cards) > 1 else len(selected_ids) == 1
                    if complete and backend == LOCAL and selected_ids != primary_ids:
                        # Require independent retrieval support when the small
                        # model proposes switching the subject of a question.
                        ranking = self.search.rank(s["query"])
                        _, best_score, best_sim, best_lex = ranking[0]
                        contenders = {key for key, score, sim, lex in ranking[:2]
                                      if score >= best_score - .025 and sim >= best_sim and lex >= best_lex}
                        complete = selected_ids <= contenders
                    if complete:
                        selected = candidate
                        note = "已采用模型选择的证据，并核对来源和问题范围"
                if selected is default:
                    note = "模型选择未满足格式、来源或检索一致性要求，已使用首选依据"
            except (RuntimeError, TimeoutError, OSError, ValueError, KeyError) as exc:
                note = "模型调用失败，已使用检索依据。" + str(exc)
        answers = {}
        for code in selected:
            key, _, body = choices[code]
            answers.setdefault(key, []).append(body)
        answers = {key: "\n".join(values) for key, values in answers.items()}
        ids = list(answers)
        cards = [self.search.by_id[key] for key in ids]
        blocks = []
        for i, card in enumerate(cards, 1):
            title = "**" + card["title"] + "**\n\n" if len(cards) > 1 else ""
            blocks.append(f"{title}{answers[card['id']]}　[{i}]")
        text = "\n\n".join(blocks)
        comparison = power_comparison(s["question"], answers)
        if comparison:
            text = comparison + "\n\n" + text

        if "place" in ids:
            decision=dimensions(s["question"],self.search.by_id["place"]["answer"])
            if decision:text=decision+"\n\n"+text
        if s.get("missing"):text+="\n\n手册未提供可核实的"+"、".join(s["missing"])+"。"
        memory={"topic":cards[-1]["title"],"ids":ids}
        if ids==["error42"]:
            side=re.search(r"([左右])(?:侧|面|边|手边)",s["query"])
            if side: memory["side"]=side[1]
        return {"result":dict(text=text,model=backend,ids=ids,pages=list(dict.fromkeys(p for c in cards for p in c["pages"])),
                              action="answer",memory=memory,note=note,raw=raw,url=url)}

    def stop(self,s):
        if s["action"]=="checklist":
            card=self.search.by_id[s["selected"][0]]
            steps=self.checklist(card["id"]); cmd=s["question"].strip("？?。 ")
            pos=0 if cmd=="逐项排查" else s["memory"].get("step",-1)+1
            memory=dict(topic=card["title"],ids=[card["id"]])
            ids=[card["id"]]; pages=card["pages"]
            if cmd=="查看完整清单":
                text=card["answer"]+"　[1]"
            elif pos<len(steps):
                memory["step"]=pos
                text=f"**{card['title']} · 第 {pos+1}/{len(steps)} 项**\n\n{steps[pos]}　[1]"
            else:
                help_card=self.search.by_id["contact"]
                ids.append("contact");pages=pages+help_card["pages"]
                text="本行列出的排查项已逐项查看。若异常仍存在，请按语音及 App 提示联系售后。　[1]\n\n"+help_card["answer"]+"　[2]"
                memory={}
            return {"result":dict(text=text,action="checklist",model="手册排查清单",ids=ids,pages=pages,memory=memory,raw="",url="",note="按所选故障行逐项核对")}
        memory={"pending":s["question"]} if s["action"]=="clarify" else {}
        return {"result":dict(text=s["note"],action=s["action"],model="未调用模型",memory=memory,ids=[],pages=[],raw="",url="",note="需要补充信息" if memory else "资料不足")}

    def checklist(self,card_id):
        card=self.search.by_id.get(card_id,{})
        if card.get("section")!="故障排查" or card.get("id")=="error42":
            return []
        lines=[s.strip() for s in re.split(r"(?:^|\n)·",card["answer"]) if s.strip()]
        return lines if len(lines)>1 else []
