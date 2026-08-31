from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from openai import OpenAI

from app.core.config import get_settings
from app.core.vector_store import get_vector_store


@lru_cache
def get_model():
    settings = get_settings()
    # 嵌入模型体积较大，延迟加载能让健康检查和知识库管理接口快速启动。
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embed_model)


def embed_texts(texts: List[str]) -> List[List[float]]:
    model = get_model()
    return model.encode(texts, normalize_embeddings=True).tolist()


class HybridRetriever:
    """混合检索：关键词召回 30% + 向量召回 70%。"""

    def __init__(self, collection_name: Optional[str] = None):
        self.collection_name = collection_name
        self.inverted_index: Optional[Dict[str, set]] = None
        self.all_docs: List[Dict[str, str]] = []

    def _build_inverted_index(self) -> None:
        if self.inverted_index is not None:
            return

        self.inverted_index = defaultdict(set)
        vector_store = get_vector_store(self.collection_name)
        results = vector_store._collection.get(include=["documents", "metadatas"])
        docs = results.get("documents", [])
        metadatas = results.get("metadatas", [])

        for idx, doc in enumerate(docs):
            if not doc:
                continue
            file_name = metadatas[idx].get("file_name", "")
            # 同时提取中文、英文和数字 Token，保证中英文文档都能关键词命中。
            words = re.findall(r"[\u4e00-\u9fa5a-zA-Z0-9]+", doc.lower())
            for word in words:
                if len(word) >= 2:
                    self.inverted_index[word].add((file_name, idx))
            self.all_docs.append({"content": doc, "file_name": file_name})

    def keyword_search(self, query: str, top_k: int = 10) -> List[Tuple[str, str, float]]:
        self._build_inverted_index()
        if not self.inverted_index:
            return []

        query_words = re.findall(r"[\u4e00-\u9fa5a-zA-Z0-9]+", query.lower())
        scores = defaultdict(float)
        for word in query_words:
            if len(word) >= 2 and word in self.inverted_index:
                for file_name, idx in self.inverted_index[word]:
                    scores[(file_name, idx)] += 1

        results: List[Tuple[str, str, float]] = []
        denominator = max(len(query_words), 1)
        for (file_name, idx), score in scores.items():
            if idx < len(self.all_docs):
                results.append((file_name, self.all_docs[idx]["content"], score / denominator))
        results.sort(key=lambda row: row[2], reverse=True)
        return results[:top_k]

    def vector_search(self, query: str, top_k: int = 10) -> List[Tuple[str, str, float]]:
        query_vector = embed_texts([query])[0]
        vector_store = get_vector_store(self.collection_name)
        return vector_store.search(query_vector, top_k=top_k)

    def hybrid_search(
        self,
        query: str,
        weights: List[float] | None = None,
        top_k: int = 10,
    ) -> List[Tuple[str, str, float]]:
        weights = weights or [0.3, 0.7]
        kw_search = self.keyword_search(query, top_k * 2)
        vec_search = self.vector_search(query, top_k * 2)

        kw_scores = {content: score * weights[0] for _, content, score in kw_search}
        vec_scores = {content: (1 - distance) * weights[1] for _, content, distance in vec_search}

        final_scores = {
            content: kw_scores.get(content, 0) + vec_scores.get(content, 0)
            for content in set(kw_scores) | set(vec_scores)
        }

        final_results: List[Tuple[str, str, float]] = []
        seen = set()
        for file_name, content, _ in kw_search + vec_search:
            if content in seen:
                continue
            seen.add(content)
            final_results.append((file_name, content, final_scores.get(content, 0)))
            if len(final_results) >= top_k:
                break
        final_results.sort(key=lambda row: row[2], reverse=True)
        return final_results


def answer_question(
    question: str,
    collection_name: Optional[str] = None,
    top_k: int = 5,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, object]:
    retriever = HybridRetriever(collection_name)
    sources = retriever.hybrid_search(question, top_k=top_k)
    context = "\n\n".join(
        f"来源：{file_name}\n内容：{content}" for file_name, content, _ in sources
    )

    answer = generate_answer(question, context, history or [])
    return {
        "answer": answer,
        "sources": [
            {"file_name": file_name, "content": content, "similarity": score}
            for file_name, content, score in sources
        ],
        "query": question,
        "collection_name": collection_name or get_settings().chroma_collection,
    }


def generate_answer(question: str, context: str, history: List[Dict[str, str]]) -> str:
    settings = get_settings()
    if not context.strip():
        return "未在当前知识库中检索到相关内容，请先上传文档或切换知识库。"

    if not settings.deepseek_api_key:
        return f"### 基于知识库的参考内容\n\n{context[:2000]}\n\n> 未配置 DeepSeek API Key，当前返回检索上下文。"

    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
    messages = [
        {
            "role": "system",
            "content": "你是企业知识库问答助手。只能基于给定参考资料回答，无法确认时要明确说明。",
        }
    ]
    messages.extend(history[-6:])
    messages.append(
        {
            "role": "user",
            "content": f"参考资料：\n{context}\n\n问题：{question}\n\n请用 Markdown 结构化回答。",
        }
    )

    extra_body = {
        "thinking": {"type": "enabled" if settings.deepseek_thinking_enabled else "disabled"}
    }
    response = client.chat.completions.create(
        model=settings.deepseek_model,
        messages=messages,
        extra_body=extra_body,
    )
    return response.choices[0].message.content or ""
