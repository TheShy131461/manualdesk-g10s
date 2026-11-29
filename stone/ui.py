"""Single-product UI shared by start.cmd and the normal app.py entry."""
import os
import gradio as gr
from stone.agent import Assistant
from stone.archive import PDF, PRODUCT, crop, annotated_page
from providers import LOCAL, PANEL, API

def build_ui():
    agent=Assistant()
    search=agent.search
    version=search.info["version"]
    sections=list(dict.fromkeys(c["section"] for c in search.cards))

    def sources(ids,mode="操作区域"):
        cards=[search.by_id[i] for i in ids]
        pictures=[]; citations=[]
        for k,c in enumerate(cards,1):
            citations.append(f"**[{k}] {c['title']}**　PDF 第 "+ "、".join(map(str,c["pages"]))+" 页\n\n"+c["answer"])
            if mode=="操作区域" and c["figures"]:
                for box in c["figures"]:
                    pictures.append((crop(version,tuple(box)),f"[{k}] {c['title']} · PDF {box[0]}"))
            else:
                for page in c["pages"]:
                    rects=tuple(tuple(b) for b in c["regions"] if b[0]==page)
                    pictures.append((annotated_page(version,page,rects),f"[{k}] {c['title']} · PDF {page}"))
        return pictures,"\n\n---\n\n".join(citations)

    def ask(q,backend,history,memory,mode):
        if not q or not q.strip() or len(q)>1200: raise gr.Error("请输入 1 至 1200 字的问题。")
        messages=list(history or [])+[{"role":"user","content":q}]
        yield "",messages,memory,[],[],"","正在检索手册…","",gr.update(visible=False)
        try:
            result=agent.ask(q,backend,memory)
            ids=result["ids"]
            gallery,citations=sources(ids,mode)
            status=f"{result['model']} · {result['ms']/1000:.2f} 秒 · {result['note']}"
            if result["url"]: status+=" · [查看本轮协作记录]("+result["url"]+")"
            reading_check=result["memory"].get("can_step",False) or (len(ids)==1 and bool(agent.checklist(ids[0])))
            next_action="已检查，继续" if "step" in result["memory"] or result["action"]=="checklist" else "逐项排查"
            yield "",messages+[{"role":"assistant","content":result["text"]}],result["memory"],ids,gallery,citations,status,result["raw"],gr.update(visible=reading_check,value=next_action)
        except Exception as exc:
            yield q,messages+[{"role":"assistant","content":"请求未完成。"+str(exc)}],memory,[],[],"","可以重试。","",gr.update(visible=False)

    def choices(section):
        return [(c["title"],c["id"]) for c in search.cards if c["section"]==section]
    def reader(i):
        c=search.by_id[i]
        pics,_=sources([i],"原页定位")
        return "### "+c["title"]+"\n\n"+c["answer"],pics,c["raw"]
    def switch(section):
        group=choices(section)
        first=group[0][1]
        return (gr.Dropdown(choices=group,value=first),*reader(first))

    css="""
    .gradio-container {max-width:1340px!important;margin:auto!important}
    #heading h1 {font-weight:650;letter-spacing:-.035em;color:#164f49;margin-bottom:0}
    #heading p {color:#4c6561;font-size:15px}
    #desk-status {min-height:30px;color:#427069}
    """
    start_section="安装与联网"
    first=choices(start_section)[0][1]
    initial=reader(first)
    with gr.Blocks(title="ManualDesk · 石头 G10S Pro",css=css,theme=gr.themes.Soft(primary_hue="teal",neutral_hue="slate",font=["Segoe UI","Microsoft YaHei","sans-serif"])) as ui:
        gr.Markdown(f"# 石头 G10S Pro 使用助手\n扫拖机器人与自清洁基座　·　{search.info['pages']} 页手册　·　{len(search.cards)} 个知识条目",elem_id="heading")
        with gr.Tab("手册问答"):
            memory=gr.State({}); selected=gr.State([])
            with gr.Row():
                with gr.Column(scale=6,min_width=340):
                    backend=gr.Dropdown([LOCAL,PANEL,API],value=LOCAL,label="回答模型")
                    history=gr.Chatbot(type="messages",label="问答与故障排查",height=340,show_copy_button=True)
                    q=gr.Textbox(label="问题",placeholder="例如：基座红灯一直亮，先检查什么？",lines=2,max_lines=5)
                    with gr.Row():
                        send=gr.Button("查手册",variant="primary")
                        step=gr.Button("逐项排查",visible=False)
                        clear=gr.Button("新对话")
                    status=gr.Markdown(elem_id="desk-status")
                    gr.Examples([["红灯亮了怎么办？"],["错误 42，刷子停在清洗槽右侧怎么办？"],["主刷和边刷分别多久换一次？"],["风道堵了，怎么清理并装回去？"]],q,label="试一题")
                with gr.Column(scale=5,min_width=310):
                    mode=gr.Radio(["操作区域","原页定位"],value="操作区域",label="手册配图")
                    gallery=gr.Gallery(label="手册依据",columns=1,height=335,object_fit="contain")
                    cite=gr.Markdown()
                    with gr.Accordion("查看模型原始输出",open=False):
                        raw=gr.Textbox(show_label=False,interactive=False,lines=4)
            args=[q,backend,history,memory,mode]; outs=[q,history,memory,selected,gallery,cite,status,raw,step]
            send.click(ask,args,outs,api_name="ask",concurrency_id="ask",concurrency_limit=2)
            q.submit(ask,args,outs,api_name=False,concurrency_id="ask",concurrency_limit=2)
            mode.change(sources,[selected,mode],[gallery,cite],api_name=False)
            step.click(ask,[step,backend,history,memory,mode],outs,api_name=False,concurrency_id="ask",concurrency_limit=2)
            clear.click(lambda:("",[],{},[],[],"","","",gr.update(visible=False)),outputs=outs,api_name=False)
        with gr.Tab("按章节查阅"):
            with gr.Row():
                section=gr.Dropdown(sections,value=start_section,label="章节")
                topic=gr.Dropdown(choices(start_section),value=first,label="知识条目",filterable=True)
            with gr.Row():
                with gr.Column():
                    reading=gr.Markdown(initial[0])
                    with gr.Accordion("版面文字摘录",open=False):
                        transcript=gr.Textbox(value=initial[2],show_label=False,interactive=False,lines=8)
                    gr.DownloadButton("下载原版手册 PDF",value=str(PDF))
                pages=gr.Gallery(initial[1],columns=1,height=430,object_fit="contain",label="原页与定位框")
            section.change(switch,section,[topic,reading,pages,transcript],api_name=False)
            topic.input(reader,topic,[reading,pages,transcript],api_name=False)
    return ui
