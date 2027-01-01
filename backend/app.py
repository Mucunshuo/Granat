#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRPO 微调模型后端 API 服务（集成 RAG 心理知识库检索 + SQLite 会话存储）
"""

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import Config
from database import create_database
from model_loader import cleanup_model, get_model_loader, initialize_model
from rag import RAGEngine

# 配置日志
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(Config.LOG_FILE) if Config.LOG_FILE else logging.NullHandler(),
    ],
)
logger = logging.getLogger(__name__)

# 全局对象
model_loader = None
is_initialized = False
rag_engine = None
database = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理：启动时加载模型/RAG/数据库，关闭时释放资源。"""
    global model_loader, is_initialized, rag_engine, database

    logger.info("正在启动 GRPO 微调模型 API 服务...")

    # 初始化 RAG 与数据库（二者不依赖模型，先就绪）
    try:
        rag_engine = RAGEngine(
            knowledge_base_path=Config.KNOWLEDGE_BASE_PATH,
            embedding_model=Config.RAG_EMBEDDING_MODEL,
        )
        logger.info(
            f"RAG 已就绪：知识库 {len(rag_engine.entries)} 条，"
            f"检索方式={'语义' if rag_engine._embedding_ready else '关键词/BM25'}"
        )
    except Exception as e:
        logger.error(f"RAG 初始化失败: {e}")
        rag_engine = None

    try:
        database = create_database(
            backend=Config.DATABASE_BACKEND,
            db_path=Config.DATABASE_PATH,
            db_url=Config.DATABASE_URL,
        )
        backend_desc = (
            Config.DATABASE_URL
            if Config.DATABASE_BACKEND.lower() == "postgresql"
            else Config.DATABASE_PATH
        )
        logger.info(f"数据库已就绪 ({Config.DATABASE_BACKEND}): {backend_desc}")
    except Exception as e:
        logger.error(f"数据库初始化失败: {e}")
        database = None

    # 初始化模型
    try:
        config = Config.get_model_config()
        is_initialized = initialize_model(config)
        if is_initialized:
            model_loader = get_model_loader(config)
            logger.info("模型初始化成功")
        else:
            logger.error("模型初始化失败")
    except Exception as e:
        logger.error(f"模型启动时发生错误: {e}")
        is_initialized = False

    yield

    logger.info("正在关闭 API 服务...")
    cleanup_model()
    logger.info("API 服务已关闭")


app = FastAPI(
    title="深溪 Agent（Granat）API",
    description="面向大学生饮食障碍心理支持的 Qwen3 GRPO 微调模型 API，含 RAG 与会话存储",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    history: List[dict] = Field(default_factory=list)
    session_id: Optional[int] = None


class ChatResponse(BaseModel):
    response: str
    status: str
    timestamp: float
    session_id: Optional[int] = None


class ModelInfoResponse(BaseModel):
    status: str
    info: dict
    timestamp: float


class SessionCreateRequest(BaseModel):
    title: str = ""


def _ensure_session(request: ChatRequest, first_message: str) -> Optional[int]:
    """返回可用的会话 id（不存在则创建）。"""
    if database is None:
        return None
    session_id = request.session_id
    if session_id is None or database.get_session(session_id) is None:
        title = first_message[:20] + ("..." if len(first_message) > 20 else "")
        session_id = database.create_session(title)
    return session_id


def _save_exchange(session_id: Optional[int], user_msg: str, assistant_msg: str):
    if database is None or session_id is None:
        return
    try:
        database.add_message(session_id, "user", user_msg)
        database.add_message(session_id, "assistant", assistant_msg)
    except Exception as e:
        logger.error(f"保存消息失败: {e}")


@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "深溪 Agent（Granat）API 服务",
        "version": "2.0.0",
        "status": "running",
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "model_loaded": is_initialized,
        "rag_ready": rag_engine is not None,
        "database_ready": database is not None,
        "timestamp": time.time(),
    }


@app.get("/model/info", response_model=ModelInfoResponse)
async def get_model_info():
    """获取模型信息"""
    if not is_initialized or model_loader is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    try:
        info = model_loader.get_model_info()
        return ModelInfoResponse(status="success", info=info, timestamp=time.time())
    except Exception as e:
        logger.error(f"获取模型信息失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取模型信息失败: {str(e)}")


@app.get("/crisis/hotlines")
async def get_crisis_hotlines():
    """获取危机求助热线"""
    if rag_engine is None:
        return {"hotlines": []}
    return {"hotlines": rag_engine.get_crisis_hotlines()}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """聊天接口（优先危机干预，其次 RAG 增强生成）"""
    # 危机识别优先：命中则不调用模型，直接返回预设的安全话术
    if rag_engine is not None:
        crisis_msg = rag_engine.detect_crisis(request.message)
        if crisis_msg:
            session_id = _ensure_session(request, request.message)
            _save_exchange(session_id, request.message, crisis_msg)
            return ChatResponse(
                response=crisis_msg,
                status="crisis",
                timestamp=time.time(),
                session_id=session_id,
            )

    if not is_initialized or model_loader is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    system_prompt = rag_engine.build_system_prompt(request.message) if rag_engine else None

    try:
        start_time = time.time()
        response = model_loader.generate_response(
            prompt=request.message,
            history=request.history,
            system_prompt=system_prompt,
        )
        generation_time = time.time() - start_time
        logger.info(f"生成回复完成，耗时: {generation_time:.2f} 秒")

        session_id = _ensure_session(request, request.message)
        _save_exchange(session_id, request.message, response)

        return ChatResponse(
            response=response,
            status="success",
            timestamp=time.time(),
            session_id=session_id,
        )
    except Exception as e:
        logger.error(f"生成回复失败: {e}")
        raise HTTPException(status_code=500, detail=f"生成回复失败: {str(e)}")


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """流式聊天接口（SSE）"""
    crisis_msg = rag_engine.detect_crisis(request.message) if rag_engine else None

    def event_generator():
        collected: List[str] = []

        # 危机场景直接返回安全话术
        if crisis_msg:
            yield f"data: {json.dumps(crisis_msg, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            return

        if not is_initialized or model_loader is None:
            yield f"data: [ERROR] {json.dumps('模型未加载', ensure_ascii=False)}\n\n"
            return

        system_prompt = rag_engine.build_system_prompt(request.message) if rag_engine else None
        try:
            for token in model_loader.stream_response(
                prompt=request.message,
                history=request.history,
                system_prompt=system_prompt,
            ):
                collected.append(token)
                yield f"data: {json.dumps(token, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"流式生成回复失败: {e}")
            yield f"data: [ERROR] {json.dumps(str(e), ensure_ascii=False)}\n\n"
            return

        session_id = _ensure_session(request, request.message)
        _save_exchange(session_id, request.message, "".join(collected))

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/sessions")
async def list_sessions():
    """列出历史会话"""
    if database is None:
        raise HTTPException(status_code=503, detail="数据库未就绪")
    return {"sessions": database.list_sessions()}


@app.post("/sessions")
async def create_session(request: SessionCreateRequest):
    """创建会话"""
    if database is None:
        raise HTTPException(status_code=503, detail="数据库未就绪")
    session_id = database.create_session(request.title)
    return {"session_id": session_id}


@app.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: int):
    """获取某个会话的消息记录"""
    if database is None:
        raise HTTPException(status_code=503, detail="数据库未就绪")
    if database.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"session_id": session_id, "messages": database.get_messages(session_id)}


@app.post("/model/reload")
async def reload_model():
    """重新加载模型"""
    global model_loader, is_initialized

    try:
        cleanup_model()
        config = Config.get_model_config()
        is_initialized = initialize_model(config)
        if is_initialized:
            model_loader = get_model_loader(config)
            return {"message": "模型重新加载成功", "status": "reloaded"}

        return {"message": "模型重新加载失败", "status": "failed"}
    except Exception as e:
        logger.error(f"重新加载模型失败: {e}")
        raise HTTPException(status_code=500, detail=f"重新加载模型失败: {str(e)}")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """全局异常处理器"""
    logger.error(f"未处理的异常: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "服务器内部错误", "timestamp": time.time()},
    )


if __name__ == "__main__":
    server_config = Config.get_server_config()
    logger.info(f"启动服务器: {server_config['host']}:{server_config['port']}")

    # 直接传入 app 对象，避免 uvicorn 以字符串导入造成二次加载
    uvicorn.run(
        app,
        host=server_config["host"],
        port=server_config["port"],
        log_level=Config.LOG_LEVEL.lower(),
    )
