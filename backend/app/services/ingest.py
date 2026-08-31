from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import List

from docx import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from openpyxl import load_workbook
from pypdf import PdfReader

from app.core.config import get_settings


TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json", ".log"}
EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xltx", ".xltm"}


def read_text_from_file(file_path: Path) -> str:
    """读取不同格式文件，并统一转换为纯文本。"""

    suffix = file_path.suffix.lower()

    if suffix in TEXT_SUFFIXES:
        for encoding in ("utf-8", "utf-16", "gbk"):
            try:
                return file_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        return file_path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if not text.strip():
            # 图片型 PDF 无法直接抽取文字时，按说明书调用 Qwen-VL OCR。
            text = extract_text_with_qwen_vl(str(file_path))
        return text

    if suffix == ".docx":
        doc = Document(str(file_path))
        return "\n".join(paragraph.text for paragraph in doc.paragraphs)

    if suffix in EXCEL_SUFFIXES:
        wb = load_workbook(str(file_path), data_only=True)
        parts: List[str] = []
        for sheet in wb.worksheets:
            parts.append(f"工作表：{sheet.title}")
            for row in sheet.iter_rows(values_only=True):
                row_text = " ".join(str(cell) for cell in row if cell is not None)
                if row_text.strip():
                    parts.append(row_text)
        return "\n".join(parts)

    raise ValueError(f"不支持的文件格式：{suffix}")


def extract_text_with_qwen_vl(pdf_path: str) -> str:
    """使用通义千问 qwen-vl-plus 提取图片型 PDF 文本。"""

    settings = get_settings()
    if not settings.dashscope_api_key:
        return ""

    # PyMuPDF 只在图片型 PDF OCR 时加载，避免 DLL 问题影响普通接口启动。
    import fitz
    import dashscope
    from dashscope import MultiModalConversation

    dashscope.api_key = settings.dashscope_api_key
    doc = fitz.open(pdf_path)
    full_text: List[str] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap()
        img_buffer = pix.tobytes("jpg")
        img_base64 = base64.b64encode(img_buffer).decode("utf-8")

        response = MultiModalConversation.call(
            model=settings.qwen_vl_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": f"data:image/jpeg;base64,{img_base64}"},
                        {"type": "text", "text": "请提取图片中的所有文字，保持原有格式。"},
                    ],
                }
            ],
        )

        if response.status_code == 200:
            content = response.output.choices[0].message.content
            text = "".join(item.get("text", "") for item in content if item.get("text"))
            full_text.append(text)

    return "\n\n".join(full_text)


def split_text(text: str, source_file: str = "") -> List[str]:
    """清洗空行后进入分层切片流程。"""

    cleaned_lines = []
    for line in text.splitlines():
        stripped = re.sub(r"\s+", " ", line).strip()
        if stripped:
            cleaned_lines.append(stripped)
    cleaned = "\n".join(cleaned_lines)
    if not cleaned:
        return []
    return split_text_by_paragraphs(cleaned, source_file)


def split_text_by_headers(text: str) -> List[str]:
    headers_to_split = [
        ("#", "大章节"),
        ("##", "小节"),
        ("###", "小点"),
        ("####", "段落"),
    ]
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split)
    docs = header_splitter.split_text(text)

    chunks: List[str] = []
    for doc in docs:
        chunk_content = doc.page_content.strip()
        if not chunk_content:
            continue

        # 把标题路径写回切片，避免检索时丢失章节上下文。
        header_parts = []
        for level in ["大章节", "小节", "小点", "段落"]:
            if level in doc.metadata:
                header_parts.append(doc.metadata[level])
        if header_parts:
            chunk_content = f"{' > '.join(header_parts)}\n\n{chunk_content}"
        chunks.append(chunk_content)
    return chunks


def split_text_by_paragraphs(text: str, source_file: str = "") -> List[str]:
    settings = get_settings()
    suffix = Path(source_file).suffix.lower() if source_file else ""
    if suffix == ".md":
        return split_text_by_headers(text)

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "大章节"),
            ("##", "小节"),
            ("###", "小点"),
            ("####", "段落"),
        ]
    )
    header_chunks = header_splitter.split_text(text)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.max_chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", ".", " ", ""],
    )

    final_chunks: List[str] = []
    for chunk in header_chunks:
        content = chunk.page_content.strip()
        if not content:
            continue
        if len(content) <= settings.max_chunk_size:
            final_chunks.append(content)
        else:
            final_chunks.extend(text_splitter.split_text(content))
    return final_chunks
