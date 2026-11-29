"""Interpret small manual tasks before matching evidence; no benchmark dependencies."""
import re
from dataclasses import dataclass
from decimal import Decimal
from stone.search import canonical, normalize

# Independent requested properties. Keys describe fields, not prewritten answers.
@dataclass(frozen=True)
class Field:
    label:str
    pattern:str
    card:str|None

FIELDS=(
    Field("主机重量",r"净重|重量|多重|多少公[斤克]|几公斤|几千克","robot-spec"),
    Field("电池容量",r"电池.{0,4}容量|毫安时|mah","robot-spec"),
    Field("充电时间",r"充电(?:耗时|时间|用时)|充满(?:电)?.{0,8}(?:多久|小时|用时|时间)","robot-spec"),
    Field("额定功率",r"多少[瓦w]|功率|耗电瓦数","power"),
    Field("售价",r"价格|售价|定价|多少钱|卖多少|卖几块",None),
    Field("续航",r"续航|(?:一次|满电|充满后).{0,8}(?:扫|运行|用|工作)(?:多久|多长|几小时)",None),
    Field("吸力数值",r"(?:最大|峰值|多少).{0,3}吸力|吸力.{0,6}(?:多少|峰值|帕|pa)",None),
    Field("噪声指标",r"分贝|声压级|噪声频谱|噪音值",None),
    Field("水箱或尘盒容积",r"(?:净水箱|水箱|污水箱|尘盒|尘袋).{0,9}(?:容积|容量|几升|多少升)",None),
    Field("计算硬件规格",r"处理器|芯片|运行内存|内存容量|cpu|gpu|ram",None),
    Field("协议版本",r"(?:蓝牙|zigbee|matter).{0,6}(?:版本|协议)|(?:matter|zigbee)协议",None),
)
DOCK=r"基[座站]|底座|充电座|集尘(?:座|时|状态)"
HOST=r"机身|主机|机器人|本体"
def specification_card(q):
    # A request for a whole unit's specifications, without a named property.
    subject = re.fullmatch(r"(?:请|麻烦|我想|我需要|告诉我|给我|列出|查一下|查查|看看|想看|看下|请问|一下|提供|列一下|说说)*"
                           r"(?:这款|这个|整台)?(机器人|机身|主机|本体|基座|基站|底座|充电座)"
                           r"(?:的)?(?:基本|主要|技术|电气)?(?:规格|参数)(?:表|清单|有哪些|是什么)?[。？?！!]*",
                           normalize(q))
    if subject:
        return "dock-spec" if re.search(DOCK,subject[1]) else "robot-spec"
    return None

def requested_fields(q):
    q=normalize(q)
    q=re.split(r"[,，]?(?:别列|不要列|别把|不用(?:列|解释)|无需列|不要报|别.{0,3}也报)",q,1)[0]
    return [f for f in FIELDS if re.search(f.pattern,q)]

def subject_power(q):
    if re.search(DOCK,q) and re.search(HOST,q):
        return ["robot-spec","dock-spec"]
    return ["dock-spec" if re.search(DOCK,q) else "robot-spec"]

def maintenance_parts(cards,q):
    """Match manual part names or component aliases, never generic cycle terms."""
    found=[]
    for c in cards:
        if c["section"]!="保养周期":continue
        name=c["id"].removeprefix("cycle-")
        aliases=c["keys"].split(" 频率",1)[0].split()
        matches=[(q.find(a),len(a)) for a in [name,*aliases] if len(a)>1 and a in q]
        if matches:
            start,width=min(matches,key=lambda v:(v[0],-v[1]))
            found.append((start,start+width,c["id"]))
    # A shorter alias nested in a specific part name cannot claim a second slot.
    return [key for i,j,key in sorted(found) if not any(a<=i and j<=b and (a,b)!=(i,j) for a,b,_ in found)]

def power_comparison(q,answers):
    if not (re.search("更大|更高|较大|谁大|哪个大|差多少",q) and re.search("功率|瓦",q)):
        return ""
    measurements={}
    for key,label in [("robot-spec","主机"),("dock-spec","基座集尘状态")]:
        match=re.search(r"功率(?:为)?\s*([\d.]+)\s*[wW]",answers.get(key,""))
        if not match:return ""
        measurements[label]=Decimal(match[1])
    high,low=sorted(measurements,key=measurements.get,reverse=True)
    return f"{high}的功率更高，相差 {measurements[high]-measurements[low]} W。"

def diagnostic_focus(q,memory):
    previous=memory.get("side")
    if memory.get("ids")==["error42"] and not re.search(r"换个问题|主刷|边刷|轮子|基座红灯|新的问题",q):
        side=re.search(r"([左右])(?:边|侧|面|手边)",q)
        if side: return "错误42 自清洁刷停在"+side[1]+"侧"
        if previous and re.search("另一[边侧面]|相反.{0,2}边",q):
            return "错误42 自清洁刷停在"+("右" if previous=="左" else "左")+"侧"
    return ""

def dimensions(q,reference):
    # Associate one measured clearance with its own axis, compare in metres.
    # Avoid interpreting a requested clearance or a cabinet's overall width as measured free space.
    number=r"(\d+(?:\.\d+)?|[一二两三四五六七八九十半])"
    unit=r"(厘米|公分|毫米|米|cm|mm|m)"
    axes=[("前方",r"正前方|前方|前面|前侧"),("两侧",r"两侧|两边|左侧|右侧"),("上方",r"上方|顶部|上面")]
    if not re.search("只有|只剩|只留|留了|留出|剩余|空间|够|能放|行不行|合适|距离",q):return ""
    conclusions=[]
    chinese=dict(zip("一二两三四五六七八九十半","1 2 2 3 4 5 6 7 8 9 10 0.5".split()))
    for label,axis in axes:
        match=re.search("(?:"+axis+r")[^，。；？,;?\d]{0,20}?"+number+r"\s*"+unit,q)
        threshold=re.search(label+r"(?:各)?留?大于\s*([\d.]+)\s*米",reference)
        if not (match and threshold):continue
        value=Decimal(chinese.get(match[1],match[1]))
        metres=value*{"厘米":Decimal(".01"),"公分":Decimal(".01"),"cm":Decimal(".01"),"毫米":Decimal(".001"),"mm":Decimal(".001")}.get(match[2],1)
        required=Decimal(threshold[1])
        conclusion="满足该方向的间距要求" if metres>required else "不满足该方向的间距要求"
        conclusions.append(f"{label}实际 {match[1]} {match[2]}，{conclusion}（手册要求大于 {required} 米）。")
    return "\n".join(conclusions)
