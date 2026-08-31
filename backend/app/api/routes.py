from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.vector_store import (
    create_collection,
    delete_collection,
    get_vector_store,
    list_collections,
    rename_collection,
)
from app.services.ingest import read_text_from_file, split_text
from app.services.qa import answer_question, embed_texts


router = APIRouter(prefix="/api")


class CollectionCreate(BaseModel):
    name: str = Field(min_length=3, max_length=50)


class CollectionRename(BaseModel):
    new_name: str = Field(min_length=3, max_length=50)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    collection_name: Optional[str] = None
    history: List[Dict[str, str]] = Field(default_factory=list)


@router.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    collection_name: Optional[str] = Query(default=None),
) -> Dict[str, object]:
    settings = get_settings()
    target = settings.upload_dir / file.filename
    content = await file.read()
    target.write_bytes(content)

    try:
        text = read_text_from_file(target)
        chunks = split_text(text, source_file=file.filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"文件解析失败：{exc}") from exc

    if not chunks:
        raise HTTPException(status_code=400, detail="文件内容为空，未生成任何切片")

    # 先生成嵌入向量，再写入 ChromaDB，避免半成品数据进入知识库。
    embeddings = embed_texts(chunks)
    store = get_vector_store(collection_name)
    store.add_texts(chunks, embeddings, file.filename)

    return {
        "message": "上传并入库成功",
        "file_name": file.filename,
        "chunks": len(chunks),
        "collection_name": collection_name or settings.chroma_collection,
    }


@router.post("/query")
def query_knowledge(req: QueryRequest) -> Dict[str, object]:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    return answer_question(req.question, req.collection_name, req.top_k, req.history)


@router.get("/collections")
def collections() -> Dict[str, List[str]]:
    names = list_collections()
    if get_settings().chroma_collection not in names:
        create_collection(get_settings().chroma_collection)
        names = list_collections()
    return {"collections": names}


@router.post("/collections")
def create_collection_api(req: CollectionCreate) -> Dict[str, str]:
    create_collection(req.name)
    return {"message": "创建知识库成功", "name": req.name}


@router.put("/collections/{name}")
def rename_collection_api(name: str, req: CollectionRename) -> Dict[str, str]:
    rename_collection(name, req.new_name)
    return {"message": "重命名知识库成功", "old_name": name, "new_name": req.new_name}


@router.delete("/collections/{name}")
def delete_collection_api(name: str) -> Dict[str, str]:
    delete_collection(name)
    return {"message": "删除知识库成功", "name": name}


@router.get("/files")
def files(collection_name: Optional[str] = None) -> Dict[str, object]:
    store = get_vector_store(collection_name)
    return {"files": store.get_files(), "collection_name": collection_name or get_settings().chroma_collection}


@router.delete("/files/{file_name}")
def delete_file(file_name: str, collection_name: Optional[str] = None) -> Dict[str, str]:
    store = get_vector_store(collection_name)
    store.delete_file(file_name)
    return {"message": "删除文件成功", "file_name": file_name}


@router.get("/files/{file_name}/preview")
def preview_file(file_name: str, collection_name: Optional[str] = None) -> Dict[str, object]:
    store = get_vector_store(collection_name)
    return {"file_name": file_name, "chunks": store.preview_file(file_name)}
