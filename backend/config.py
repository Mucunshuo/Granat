import os
from typing import Optional


def _project_path(*parts: str) -> str:
    """基于本文件位置，解析项目根目录下的相对路径。"""
    base = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(base, "..", *parts))


class Config:
    # 模型配置（可通过环境变量覆盖）
    BASE_MODEL_NAME: str = os.getenv("GRANAT_BASE_MODEL", "Qwen/Qwen3-1.7B")
    PEFT_MODEL_PATH: str = os.getenv(
        "GRANAT_PEFT_MODEL_PATH",
        _project_path("grpo_peft_finetuned_model"),
    )

    # 知识库与数据库配置
    KNOWLEDGE_BASE_PATH: str = os.getenv(
        "GRANAT_KNOWLEDGE_BASE",
        _project_path("data", "knowledge_base.json"),
    )
    # 数据库后端：sqlite（默认，零依赖）| postgresql
    DATABASE_BACKEND: str = os.getenv("GRANAT_DB_BACKEND", "sqlite")
    DATABASE_PATH: str = os.getenv(
        "GRANAT_DATABASE",
        _project_path("data", "granat.db"),
    )
    # PostgreSQL 连接串（仅 DATABASE_BACKEND=postgresql 时使用）
    DATABASE_URL: str = os.getenv("GRANAT_DATABASE_URL", "")
    RAG_TOP_K: int = int(os.getenv("GRANAT_RAG_TOP_K", "3"))
    # 可选：配置 sentence-transformers 模型名以启用语义检索（留空则用关键词检索）
    RAG_EMBEDDING_MODEL: Optional[str] = os.getenv("GRANAT_EMBEDDING_MODEL", "") or None

    # 服务配置
    HOST: str = os.getenv("GRANAT_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("GRANAT_PORT", "8000"))
    DEBUG: bool = os.getenv("GRANAT_DEBUG", "false").lower() in ("1", "true", "yes")

    # 模型推理配置
    MAX_LENGTH: int = int(os.getenv("GRANAT_MAX_LENGTH", "512"))
    TEMPERATURE: float = float(os.getenv("GRANAT_TEMPERATURE", "0.7"))
    TOP_P: float = float(os.getenv("GRANAT_TOP_P", "0.9"))
    DO_SAMPLE: bool = os.getenv("GRANAT_DO_SAMPLE", "true").lower() in ("1", "true", "yes")

    # 并发配置
    MAX_CONCURRENT_REQUESTS: int = int(os.getenv("GRANAT_MAX_CONCURRENT", "10"))
    REQUEST_TIMEOUT: int = int(os.getenv("GRANAT_REQUEST_TIMEOUT", "30"))

    # 日志配置
    LOG_LEVEL: str = os.getenv("GRANAT_LOG_LEVEL", "INFO")
    LOG_FILE: Optional[str] = os.getenv("GRANAT_LOG_FILE", "app.log")

    # CORS 配置
    ALLOWED_ORIGINS: list = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ]

    @classmethod
    def get_model_config(cls):
        return {
            "base_model_name": cls.BASE_MODEL_NAME,
            "peft_model_path": cls.PEFT_MODEL_PATH,
            "max_length": cls.MAX_LENGTH,
            "temperature": cls.TEMPERATURE,
            "top_p": cls.TOP_P,
            "do_sample": cls.DO_SAMPLE,
        }

    @classmethod
    def get_server_config(cls):
        return {
            "host": cls.HOST,
            "port": cls.PORT,
            "debug": cls.DEBUG,
        }
