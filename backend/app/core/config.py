from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """系统配置集中管理，支持通过 backend/.env 覆盖默认值。"""

    app_name: str = "dx-rag-demo"
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])
    chroma_collection: str = "knowledge_chunks"
    chroma_persist_dir: Path = BASE_DIR.parent / "chroma_db"
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    upload_dir: Path = BASE_DIR.parent / "uploads"
    max_chunk_size: int = 800
    chunk_overlap: int = 120

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    # DeepSeek 官方新模型名；deepseek-chat 将于 2026-07-24 废弃。
    deepseek_model: str = "deepseek-v4-flash"
    # 为了保持原 deepseek-chat 的非思考模式行为，默认关闭思考模式。
    deepseek_thinking_enabled: bool = False

    # 图片型 PDF 使用通义千问图像理解模型做 OCR。
    dashscope_api_key: str = ""
    qwen_vl_model: str = "qwen3.7-plus"

    class Config:
        env_file = BASE_DIR.parent / ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    return settings
