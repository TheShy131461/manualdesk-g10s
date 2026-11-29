# 石头 G10S Pro 使用手册助手

基于 MiniMind 的 Windows 本地问答程序。输入安装、使用或故障问题后，界面给出答复、PDF 页码和对应原图。默认只处理本仓库内的 25 页 G10S Pro 课程用手册。

## 启动

在 Windows x64 安装 Python 3.13 后，在仓库根目录用命令提示符运行以下命令。首次准备模型需要联网。

```bat
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python prepare_models.py
.venv\Scripts\python -m stone.prepare_reranker
.venv\Scripts\python -m stone.archive
start.cmd
```

浏览器默认打开 http://127.0.0.1:7865 。可以先试“基座集尘时的功率是多少？”，再到右侧核对第 19 页。也可以在条目浏览页按章节翻阅。启动脚本支持用 `MANUAL_PORT` 更改网页端口。

| 回答模型 | 工作方式 |
| --- | --- |
| MiniMind 本地 | 在本机筛选证据，用手册条目组织回答。首次使用时自动启动本地推理服务。 |
| DeepSeek 协作面板 | 需本机已安装并配置可见的 DeepSeek 面板，可用 `DEEPSEEK_PANEL_HELPER` 指定其 deepseek.py。界面逐轮发送全册原文，核对返回的引文，保留面板记录。验收模型为 deepseek-flash。 |
| 自定义兼容 API | 供其他兼容 Chat Completions 的服务接入。启动前设置 `MANUAL_API_BASE`、`MANUAL_API_MODEL`，按服务要求设置 `MANUAL_API_KEY`。此入口使用候选证据流程。 |

## 代码与验收

- `app.py` 和 `stone/ui.py` 为网页入口。`stone/archive.py` 根据版面标注建立手册归档，`stone/search.py` 负责检索。
- `stone/agent.py`、`stone/planning.py` 负责回答、追问与逐项排查，`stone/manual_reader.py` 负责全册阅读与引文核对，`providers.py` 连接模型。
- [中期报告（PDF）](docs/史贺元_杨超.pdf) · [可编辑 Word](docs/史贺元_杨超.docx) · [各轮分数](tests/capability/rounds.json)
- [合并题库](tests/capability/combined_v2.json) 包含 54 个场景、67 轮问答。使用 Python 运行 `python tests/capability/verify.py` 即可按原评分规则重新计算四组已保存答卷，无需模型或调用 API。逐题规范化答文、引用编号和得分见 `answers.json`。本地裸模型的整份输出无法按题对应；对应题目按无有效作答计分，原始文本见 `minimind_book_output.txt`。
- 在完成首次准备后，`set PYTHONPATH=.` 并运行 `.venv\Scripts\python tests/capability/test_reader_contract.py` 可离线检查引用、追问历史和逐项排查。用同一 Python 运行 `tests/capability/open_book.py` 或 `tests/capability/open_book_agent.py` 加 `--help` 查看重新生成答卷的参数。DeepSeek 重跑依赖本机面板，会产生 API 调用。Git 保留原始字节以便核验题库与版本指纹。
