# DX-RAG 知识库问答系统

DX-RAG 是一个基于 Retrieval-Augmented Generation 的企业知识库问答系统。项目按说明书复刻为前后端分离结构：后端使用 FastAPI、ChromaDB、Sentence Transformers、DeepSeek 和通义千问 Qwen-VL；前端使用 Next.js 14、React 和 Ant Design。

## 目录结构

```text
DX-RAG/
├── backend/
│   ├── app/
│   │   ├── api/routes.py          # API 接口定义
│   │   ├── core/config.py         # 配置管理
│   │   ├── core/vector_store.py   # ChromaDB 向量存储
│   │   ├── services/ingest.py     # 文件读取、清洗、切片、图片型 PDF OCR
│   │   ├── services/qa.py         # 混合检索与问答生成
│   │   └── main.py                # FastAPI 入口
│   ├── chroma_db/                 # 向量数据库持久化目录
│   ├── models/                    # 本地嵌入模型目录
│   ├── uploads/                   # 上传文件目录
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── app/page.tsx               # 主页面
│   ├── app/globals.css
│   ├── next.config.js
│   └── package.json
└── README.md
```

## 核心功能

- 多知识库管理：创建、切换、重命名、删除知识库。
- 多格式文件入库：支持 `.txt`、`.md`、`.csv`、`.json`、`.pdf`、`.docx`、`.xlsx`、`.xlsm`。
- 文件清洗与切片：按 Markdown 标题、段落和递归字符切分，默认 `800` 字符、`120` 字符重叠。
- 混合检索：关键词倒排索引占 30%，向量检索占 70%。
- 知识库问答：检索 Top-K 片段后调用 DeepSeek 生成 Markdown 回答。
- 图片型 PDF：普通 PDF 抽取为空时，调用通义千问图像理解模型 `qwen3.7-plus` 做 OCR。

## 后端启动

```bash
cd backend
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

配置 `backend/.env`：

```env
DEEPSEEK_API_KEY=your-deepseek-key
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_THINKING_ENABLED=false
DASHSCOPE_API_KEY=your-dashscope-key
QWEN_VL_MODEL=qwen3.7-plus
EMBED_MODEL=models/bge-small-zh-v1.5
```

> DeepSeek 官方当前模型名为 `deepseek-v4-flash` 和 `deepseek-v4-pro`。原 `deepseek-chat` / `deepseek-reasoner` 将废弃；本项目默认使用 `deepseek-v4-flash`，并关闭 thinking 以保持原 chat 模型的非思考模式行为。

> `DASHSCOPE_API_KEY` 用于通义千问图像理解模型做图片型 PDF OCR。阿里云百炼当前图像与视频理解模型列表中包含 `qwen3.7-plus` 和 `qwen3.5-omni-plus`，本项目默认使用 `qwen3.7-plus`。

> `EMBED_MODEL` 默认指向本地 `backend/models/bge-small-zh-v1.5`。请将 BGE 中文嵌入模型放入该目录，或改为可由 Sentence Transformers 加载的模型名。

## 前端启动

```bash
cd frontend
npm install
npm run dev
```

浏览器访问 `http://localhost:3000`。如果后端不是 `http://localhost:8000`，请设置：

```env
NEXT_PUBLIC_API_BASE=http://your-backend-host:8000/api
```

## API

| 接口 | 方法 | 功能 |
| --- | --- | --- |
| `/api/health` | GET | 健康检查 |
| `/api/upload` | POST | 上传文件并入库 |
| `/api/query` | POST | 知识库问答 |
| `/api/collections` | GET/POST | 获取或创建知识库 |
| `/api/collections/{name}` | PUT/DELETE | 重命名或删除知识库 |
| `/api/files` | GET | 获取文件列表 |
| `/api/files/{file_name}` | DELETE | 删除文件 |
| `/api/files/{file_name}/preview` | GET | 预览文件切片 |

## 视觉模型

图片型 PDF OCR 使用通义千问图像理解模型：

```env
DASHSCOPE_API_KEY=your-dashscope-key
QWEN_VL_MODEL=qwen3.7-plus
```

重要业务逻辑已在代码中添加中文注释，包括文件清洗、图片型 PDF OCR、标题路径保留、混合检索权重、对话历史截断和入库顺序控制。
