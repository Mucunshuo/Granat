# 修复记录（本次完善内容）

> 目标：先修 bug，让项目能正常跑起来（推理服务路径：后端 FastAPI + 前端静态站 + 启动脚本）。

## 后端

### `backend/model_loader.py`
- 修复**回复截断 bug**：原 `generated_text[len(text):]` 用「未分词字符串长度」去切「token 解码结果」，长度不对应，会导致回复被截断/错位。改为记录 `input_ids` 长度，仅解码「新生成」的 token。
- 修复 **CPU 兼容 bug**：原无条件 `torch_dtype=torch.float16`，在无 GPU 机器上会直接报错。现按 `cuda`/`cpu` 分别使用 `float16`/`float32`。
- 移除顶部 `Qwen3Tokenizer` 的坏导入（try/except 两个分支都会 ImportError，且该导入未被使用，会导致后端无法启动）。
- 补上 `self.base_model` 的 `__init__` 初始化，避免加载失败后 `unload_model` 抛 `AttributeError`。
- 新增 `stream_response()` 逐 token 流式生成（配合 `/chat/stream`）。

### `backend/app.py`
- 用 `lifespan` 上下文管理器替代已废弃的 `@app.on_event("startup"/"shutdown")`。
- 修复 `history: Optional[List[dict]] = []` 可变默认值，改用 `Field(default_factory=list)`。
- 将 `/chat/stream` 改为真正的 SSE 流式接口（JSON 编码每个分片，避免换行破坏 SSE 帧）。
- 修复 `uvicorn.run("app:app")` 二次导入问题，改为直接传 `app` 对象。
- 简化 `/model/reload`，改为同步重载。

### `backend/config.py`
- 配置项支持通过环境变量覆盖（`GRANAT_*`）。
- `PEFT_MODEL_PATH` 改为基于 `__file__` 解析的绝对路径，避免依赖启动时的工作目录。

### `backend/requirements.txt`
- 修正与 Qwen3 不兼容的依赖版本：`transformers>=4.51.0`、`peft>=0.10.0`、`accelerate>=0.30.0`、`torch>=2.1.0`（原 `transformers>=4.37`/`peft==0.6.0` 无法加载 Qwen3）。

## 前端

### `frontend/script.js`
- 修复**发送按钮在回复打字结束后不恢复可用**的 bug（打字机结束时未刷新按钮状态）。
- 新增 `isSending` 状态，防止请求进行中重复发送（原 `isTyping` 覆盖不了网络等待期）。
- 移除 bot 消息模板中无用的动态 `id`（`bot-message-${Date.now()}`）。

### `frontend/index.html`
- 修复 favicon 指向不存在的 `assets/favicon.ico`（404），改为内联 SVG data URI。

## 启动 / 部署

### `start_all.py`
- 修复类名拼写错误 `GRPODeplyment` → `GRPODeployment`。
- 依赖安装改为可选（`--skip-install`），避免每次启动都重装 torch；新增 `--no-browser`。
- 前端改用 `python -m http.server 3000 --directory frontend`（无需 `cd`，避免目录切换副作用）。
- Python 版本检查从 3.8 提高到 3.9（transformers 4.51 要求）。

### `deployment/start_frontend.bat/.sh`
- 移除冗余的 npm 分支（前端是纯静态站，`package.json` 的 `start` 本就只是调 Python），统一用 `python -m http.server`。

## 文档

### `README.md`
- 修复错误的 `git clone https://github.com/Granat/Granat.git` → 正确仓库地址。
- 澄清根 `requirements.txt`（微调训练依赖）与 `backend/requirements.txt`（运行推理依赖）的用途。
- 修正模型列表表格、补全「模型评估」占位说明。

### `QUICK_START.md`
- Python 版本要求从 3.8 更新为 3.9+；补充 `--skip-install` 说明。

## 未改动 / 待办
- 微调训练脚本（`grpo_finetune*.py` 等）、模型权重、数据集文件未纳入本次修复范围。
- 更丰富的心理专业知识库、数据库迁移 MySQL/PostgreSQL、语义检索调优为后续方向。

---

# 第二阶段：前端定位重构 + RAG/数据库/知识库

## 前端定位重构
- 标题/副标题改为「深溪 Agent · 饮食障碍心理支持」，欢迎语、占位符对齐产品定位。
- 新增**免责声明**（不构成诊断/治疗建议）。
- 新增**危机提示横幅**：前端本地识别自伤/轻生等关键词，即时展示求助热线（12356 等）。
- 危机回复（后端 status=crisis）用特殊样式高亮展示。
- 新增会话 id 传递，与后端会话存储联动。

## RAG（检索增强）
- 新增 `backend/rag.py`：知识库加载、BM25/关键词检索（无依赖）、可选 sentence-transformers 语义检索、危机识别、system 提示构建。
- 新增 `data/knowledge_base.json`：饮食障碍科普（厌食/贪食/暴食/异食/体象/情绪性进食等）+ 自助技巧 + 求助资源 + 危机干预话术与热线。

## 数据库（SQLite）
- 新增 `backend/database.py`：会话（sessions）与消息（messages）持久化，零外部依赖。
- 新增接口：`GET/POST /sessions`、`GET /sessions/{id}/messages`。

## 后端集成
- `app.py`：危机识别优先（命中直接返回安全话术，不调用模型）；正常问答走 RAG 增强生成；保存会话与消息。
- `model_loader.py`：`generate_response`/`stream_response` 支持 `system_prompt` 注入。
- `config.py`：新增知识库路径、数据库路径、RAG top_k、可选 embedding 模型等配置（环境变量可覆盖）。
