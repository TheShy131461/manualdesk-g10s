import json
from unittest.mock import patch
from stone import manual_reader as reader

def test_reader_contracts():
    corpus=reader.pages()
    first=corpus[0].splitlines()[0]
    claim=dict(page=1,quote=first)
    assert reader.check_sources([claim])[0]["page"]==1
    error=dict(action="answer",reply="无法验证",sources=[dict(page=1,quote="本册根本不存在的证据摘录")])
    ok=dict(action="answer",reply="这是使用说明书。",sources=[claim],can_step=False)
    follow=dict(action="clarify",reply="你说的是哪种机器？",sources=[],can_step=False)
    seen=[]
    def response(prompt,question):
        seen.append(prompt)
        data=[ok,follow,error][len(seen)-1]
        return dict(text=json.dumps(data,ensure_ascii=False),model="test",url="",finish="stop")
    with patch.object(reader.providers,"panel_answer",response):
        first_result=reader.respond("这是哪种文件？",{})
        assert first_result["ids"]==["pdf:1"] and first_result["text"].endswith("[1]")
        second=reader.respond("那另一本呢？",first_result["memory"])
        assert "这是哪种文件？" in seen[1] and "这是使用说明书。" in seen[1]
        assert second["action"]=="clarify" and not second["ids"]
        third=reader.respond("请再看看",second["memory"])
        assert third["action"]=="error" and not third["ids"]
    assert max(map(len,seen))<=16000
    wrong_mode=dict(ok,action="checklist")
    def packet(value):
        return dict(text=json.dumps(value,ensure_ascii=False),model="test",url="",finish="stop")
    with patch.object(reader.providers,"panel_answer",side_effect=[packet(wrong_mode),packet(ok)]) as api:
        corrected=reader.respond("列出完整的检查办法",{})
        assert corrected["action"]=="answer" and api.call_count==2 and "mode_review" in corrected
    with patch.object(reader.providers,"panel_answer",return_value=packet(wrong_mode)) as api:
        guided=reader.respond("带我一步一步排查",{})
        assert guided["action"]=="checklist" and api.call_count==1
        assert reader.guided_request("请继续",guided["memory"])

if __name__=="__main__":
    test_reader_contracts()
    print("引用、拒绝失配引文、追问历史和输入边界已通过")

