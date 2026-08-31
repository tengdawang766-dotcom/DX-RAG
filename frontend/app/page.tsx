"use client";

import {
  CloudUploadOutlined,
  DatabaseOutlined,
  DeleteOutlined,
  FileTextOutlined,
  MessageOutlined,
  PlusOutlined,
  ReloadOutlined,
  SendOutlined
} from "@ant-design/icons";
import {
  Button,
  Input,
  Layout,
  List,
  Menu,
  Modal,
  Select,
  Space,
  Typography,
  Upload,
  message
} from "antd";
import type { UploadProps } from "antd";
import React, { useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";

const { Header, Content, Sider } = Layout;
const { TextArea } = Input;
const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000/api";

type FileRow = {
  file_name: string;
  chunks: number;
};

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  sources?: Array<{ file_name: string; content: string; similarity: number }>;
};

export default function HomePage() {
  const [activeKey, setActiveKey] = useState("qa");
  const [collections, setCollections] = useState<string[]>([]);
  const [collectionName, setCollectionName] = useState<string>();
  const [files, setFiles] = useState<FileRow[]>([]);
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewTitle, setPreviewTitle] = useState("");
  const [previewChunks, setPreviewChunks] = useState<string[]>([]);

  const currentCollection = useMemo(
    () => collectionName || collections[0] || "knowledge_chunks",
    [collectionName, collections]
  );

  async function refreshCollections() {
    const res = await fetch(`${API_BASE}/collections`);
    const data = await res.json();
    setCollections(data.collections || []);
    if (!collectionName && data.collections?.length) {
      setCollectionName(data.collections[0]);
    }
  }

  async function refreshFiles(target = currentCollection) {
    const res = await fetch(`${API_BASE}/files?collection_name=${encodeURIComponent(target)}`);
    const data = await res.json();
    setFiles(data.files || []);
  }

  useEffect(() => {
    refreshCollections().catch(() => message.error("无法连接后端服务"));
  }, []);

  useEffect(() => {
    if (currentCollection) {
      refreshFiles(currentCollection).catch(() => undefined);
    }
  }, [currentCollection]);

  async function createKnowledgeBase() {
    let value = "";
    Modal.confirm({
      title: "创建知识库",
      content: <Input placeholder="请输入知识库名称" onChange={(e) => (value = e.target.value)} />,
      onOk: async () => {
        await fetch(`${API_BASE}/collections`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: value })
        });
        await refreshCollections();
        setCollectionName(value);
        message.success("知识库已创建");
      }
    });
  }

  async function deleteKnowledgeBase(name: string) {
    await fetch(`${API_BASE}/collections/${encodeURIComponent(name)}`, { method: "DELETE" });
    message.success("知识库已删除");
    setCollectionName(undefined);
    await refreshCollections();
  }

  async function renameKnowledgeBase(name: string) {
    let value = name;
    Modal.confirm({
      title: "重命名知识库",
      content: <Input defaultValue={name} onChange={(e) => (value = e.target.value)} />,
      onOk: async () => {
        await fetch(`${API_BASE}/collections/${encodeURIComponent(name)}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ new_name: value })
        });
        setCollectionName(value);
        await refreshCollections();
        message.success("知识库已重命名");
      }
    });
  }

  async function previewFile(fileName: string) {
    const res = await fetch(
      `${API_BASE}/files/${encodeURIComponent(fileName)}/preview?collection_name=${encodeURIComponent(currentCollection)}`
    );
    const data = await res.json();
    setPreviewTitle(fileName);
    setPreviewChunks(data.chunks || []);
    setPreviewOpen(true);
  }

  async function ask() {
    if (!question.trim()) return;
    const nextMessages: ChatMessage[] = [...messages, { role: "user", content: question }];
    setMessages(nextMessages);
    setQuestion("");
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          top_k: 5,
          collection_name: currentCollection,
          // 只传最近几轮对话，避免上下文过长影响响应速度。
          history: nextMessages.slice(-6).map(({ role, content }) => ({ role, content }))
        })
      });
      const data = await res.json();
      setMessages([
        ...nextMessages,
        { role: "assistant", content: data.answer || data.detail || "", sources: data.sources || [] }
      ]);
    } catch {
      message.error("问答请求失败");
    } finally {
      setLoading(false);
    }
  }

  const uploadProps: UploadProps = {
    name: "file",
    multiple: false,
    action: `${API_BASE}/upload?collection_name=${encodeURIComponent(currentCollection)}`,
    showUploadList: true,
    onChange(info) {
      if (info.file.status === "done") {
        message.success(`${info.file.name} 上传并入库成功`);
        refreshFiles();
      } else if (info.file.status === "error") {
        message.error(`${info.file.name} 上传失败`);
      }
    }
  };

  return (
    <Layout className="app-shell">
      <Sider width={232}>
        <div className="sidebar-logo">DX-RAG</div>
        <Menu
          theme="dark"
          mode="inline"
          selectedKeys={[activeKey]}
          onClick={(item) => setActiveKey(item.key)}
          items={[
            { key: "qa", icon: <MessageOutlined />, label: "知识问答" },
            { key: "upload", icon: <CloudUploadOutlined />, label: "上传文件" },
            { key: "files", icon: <FileTextOutlined />, label: "文件管理" },
            { key: "collections", icon: <DatabaseOutlined />, label: "知识库管理" }
          ]}
        />
      </Sider>
      <Layout>
        <Header style={{ background: "#fff", borderBottom: "1px solid #e5e7eb", padding: "0 24px" }}>
          <Space>
            <Typography.Text strong>当前知识库</Typography.Text>
            <Select
              value={currentCollection}
              style={{ width: 220 }}
              options={collections.map((name) => ({ label: name, value: name }))}
              onChange={setCollectionName}
            />
            <Button icon={<ReloadOutlined />} onClick={() => refreshCollections()}>
              刷新
            </Button>
          </Space>
        </Header>
        <Content className="content-wrap">
          {activeKey === "qa" && (
            <div className="panel">
              <div className="chat-list">
                {messages.length === 0 ? (
                  <Typography.Text type="secondary">请输入问题，系统会基于当前知识库进行混合检索并生成回答。</Typography.Text>
                ) : (
                  messages.map((item, index) => (
                    <div className={`message ${item.role}`} key={`${item.role}-${index}`}>
                      <ReactMarkdown>{item.content}</ReactMarkdown>
                      {item.sources?.map((source, sourceIndex) => (
                        <div className="source-box" key={`${source.file_name}-${sourceIndex}`}>
                          <Typography.Text strong>{source.file_name}</Typography.Text>
                          <Typography.Paragraph ellipsis={{ rows: 3 }}>{source.content}</Typography.Paragraph>
                        </div>
                      ))}
                    </div>
                  ))
                )}
              </div>
              <Space.Compact style={{ width: "100%", marginTop: 16 }}>
                <TextArea
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                  onPressEnter={(event) => {
                    if (event.ctrlKey) ask();
                  }}
                  autoSize={{ minRows: 1, maxRows: 3 }}
                  placeholder="输入问题，Ctrl+Enter 发送"
                />
                <Button type="primary" icon={<SendOutlined />} loading={loading} onClick={ask}>
                  发送
                </Button>
              </Space.Compact>
            </div>
          )}

          {activeKey === "upload" && (
            <div className="panel">
              <Upload.Dragger {...uploadProps}>
                <p className="ant-upload-drag-icon">
                  <CloudUploadOutlined />
                </p>
                <p className="ant-upload-text">点击或拖拽文件上传</p>
                <p className="ant-upload-hint">支持 PDF、DOCX、XLSX、TXT、Markdown、CSV、JSON。</p>
              </Upload.Dragger>
            </div>
          )}

          {activeKey === "files" && (
            <div className="panel">
              <List
                dataSource={files}
                bordered
                renderItem={(item) => (
                  <List.Item
                    actions={[
                      <Button key="preview" onClick={() => previewFile(item.file_name)}>
                        预览
                      </Button>,
                      <Button
                        key="delete"
                        danger
                        icon={<DeleteOutlined />}
                        onClick={async () => {
                          await fetch(
                            `${API_BASE}/files/${encodeURIComponent(item.file_name)}?collection_name=${encodeURIComponent(currentCollection)}`,
                            { method: "DELETE" }
                          );
                          await refreshFiles();
                        }}
                      />
                    ]}
                  >
                    <List.Item.Meta
                      avatar={<FileTextOutlined />}
                      title={item.file_name}
                      description={`切片数量：${item.chunks}`}
                    />
                  </List.Item>
                )}
              />
            </div>
          )}

          {activeKey === "collections" && (
            <div className="panel">
              <div className="toolbar">
                <Button type="primary" icon={<PlusOutlined />} onClick={createKnowledgeBase}>
                  创建知识库
                </Button>
              </div>
              <List
                bordered
                dataSource={collections}
                renderItem={(name) => (
                  <List.Item
                    actions={[
                      <Button key="use" onClick={() => setCollectionName(name)}>
                        使用
                      </Button>,
                      <Button key="rename" onClick={() => renameKnowledgeBase(name)}>
                        重命名
                      </Button>,
                      <Button key="delete" danger icon={<DeleteOutlined />} onClick={() => deleteKnowledgeBase(name)} />
                    ]}
                  >
                    <List.Item.Meta avatar={<DatabaseOutlined />} title={name} />
                  </List.Item>
                )}
              />
            </div>
          )}
        </Content>
      </Layout>
      <Modal
        title={previewTitle}
        open={previewOpen}
        footer={null}
        width={760}
        onCancel={() => setPreviewOpen(false)}
      >
        <List
          dataSource={previewChunks}
          renderItem={(chunk, index) => (
            <List.Item>
              <Typography.Paragraph>
                <Typography.Text strong>切片 {index + 1}</Typography.Text>
                <br />
                {chunk}
              </Typography.Paragraph>
            </List.Item>
          )}
        />
      </Modal>
    </Layout>
  );
}
