# # 魔搭下载Embedding模型
# from modelscope.hub.snapshot_download import snapshot_download
# emb_model_dir = snapshot_download('AI-ModelScope/bge-large-zh-v1.5',cache_dir='models')

# 功能：基于《三国.txt》文档回答问题

from langchain_openai import ChatOpenAI
from langchain.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --------------------------
# 1. 加载本地 Ollama 模型
# --------------------------
chat_model = ChatOpenAI(
    openai_api_key="ollama",
    base_url="http://localhost:11434/v1",
    model="qwen3:4b"
)

# --------------------------
# 2. 加载和分割文档（三国.txt）
# --------------------------
# 加载文件
loader = TextLoader("三国.txt", encoding='utf-8')
docs = loader.load()

# 分割文本
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
texts = text_splitter.split_documents(docs)

# --------------------------
# 3. 【关键修复】不用HuggingFaceEmbeddings
# 改用最简单的：Passage Retrieval（直接用模型做检索）
# 或者，我们直接用 LangChain 的 Dummy Retriever（返回所有文本）
# --------------------------
from langchain_community.retrievers import TFIDFRetriever

# 将文本块存入向量存储（简单的 TF-IDF 检索，不依赖复杂模型）
retriever = TFIDFRetriever.from_documents(texts)

# --------------------------
# 4. 定义提示词模板
# --------------------------
system_message = SystemMessagePromptTemplate.from_template(
"**只能根据以下已知信息回答用户问题，绝对不能编造！如果已知信息里没有答案，就说“我不知道”。**\n已知信息:{context}"
)
human_message = HumanMessagePromptTemplate.from_template(
"用户问题：{question}"
)
chat_prompt = ChatPromptTemplate.from_messages([system_message, human_message])

# --------------------------
# 5. 构建 RetrievalQA 链
# --------------------------
qa = RetrievalQA.from_chain_type(
    llm=chat_model,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": chat_prompt}
)

# --------------------------
# 6. 测试问答
# --------------------------
user_question = "桃园三结义是哪三个人？"

# 检索相关文档
print("正在检索相关文档...")
related_docs = retriever.invoke(user_question)
for i, doc in enumerate(related_docs):
    print(f"文档 {i+1}: {doc.page_content}")
    print("-" * 40)

# 问答
print("\n最终回答:")
result = qa.invoke(user_question)
print(result['result'])