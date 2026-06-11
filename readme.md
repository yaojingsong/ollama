# 使⽤开源⼤语⾔模型 Qwen2.5 搭建 — RAG 、 agent

## 1.1模型推理

- #### transformers  是⼀个⾮常流⾏的库，由 Hugging Face  提供，⽤于处理⾃然语⾔处理（ NLP ）任务。这个库中包含了 许多预训练模型以及相应的⼯具，可以⽤来进⾏⽂本⽣成、情感分析、翻译等多种任务。代码中需要  AutoModelForCausalLM  和 AutoTokenizer  ，它们是 transformers 库中的两个重要组件，它们的作⽤如下

  - #### AutoTokenizer:这是⼀个⾃动化的分词器类，可以根据指定的预训练模型⾃动选择合适的分词器。分词器的主要功能是将原始⽂本转 换为模型可以理解的形式，⽐如将句⼦分解成单词或⼦词单元，并将这些单元映射到对应的数字 ID （这个过程通常称 为 “tokenization” ）。不同的模型可能需要不同类型的分词策略，⽽ AutoTokenizer  能够根据模型名称⾃动加载正确的 分词器配置。

  - ####  AutoModelForCausalLM:这个类代表了⼀个⽤于因果语⾔建模（即给定前⽂预测下⼀个词的任务）的⾃动模型。它能够根据指定的模型名称⾃ 动加载⼀个适合做语⾔⽣成任务的预训练模型。这类模型常⽤于⽂本⽣成、对话系统等场景，

  ## 1.2为什么选择 Qwen2.5

  #### Qwen2.5 是阿里云推出的开源大语言模型，相比其他开源模型（如 Llama 2、Baichuan），具备以下优势：

  ####  - 中文支持更友好：针对中文语境、文化、成语/诗词等做了深度优化；

  ####  - 轻量版本丰富：提供 0.5B/1.8B/4B 等轻量版本，可在普通显卡（甚至CPU）本地部署；

  ####  - 兼容 OpenAI API：通过 Ollama 封装后，可直接复用 OpenAI 生态的代码（如 langchain、fastapi 对接）；

  ####  - 开源免费：商用门槛低，适合学习/中小企业落地。

  ## 1.3核心目标

  #### 本教程从「基础推理」到「RAG/Agent」逐步递进，最终实现：

  ####  1. 本地运行 Qwen2.5 完成基础对话； 

  #### 2. 搭建「后端（FastAPI）+ 前端（Streamlit/Gradio）」的可视化聊天机器人；

  ####  3. 结合 LangChain 实现检索增强生成（RAG），解决模型“知识过时/胡说”问题；

  ####  4. 落地趣味场景（成语接龙），理解 Agent 交互逻辑。

  ## 1.4 整体技术架构流程图

 ![屏幕截图 2026-03-31 140658.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20140658.png)

### 1.5代码部分

```
import torch
# 导入transformers库中的AutoModelForCausalLM(用于因果语言模型)和 AutoTokenizer(自动化的分词工具)。
from transformers import AutoModelForCausalLM, AutoTokenizer
# 检查是否有可用的CUDA设备(即NVIDIA GPU),如果有,则设置为使用GPU,否则使用CPU。
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
# 使用预训练模型Qwen2.5-0.5的分词器实例化tokenizer对象。
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
# 实例化一个预训练的因果语言模型,并将其移动到指定的device上执行。
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").to(device)
# 设置对话的提示词。
prompt = "你好"
# 定义对话历史,包括系统信息(指示助手的角色)和用户输入的提示。
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt}
]
# 使用分词器将对话历史转换为适用于模型输入的格式,并添加生成提示。
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
# 对输入文本进行分词处理,并转换为PyTorch张量格式,然后移动到指定的device上执行。
model_inputs = tokenizer([text], return_tensors="pt").to(device)
# 使用模型生成新的token序列,最大生成新的token数量为512。
generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=512)
# 截取生成的token序列,去除原始输入的部分。
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
# 将生成的token序列解码回文本,并忽略特殊token。
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
# 输出生成的响应文本。
print(response)
```

### 1.6运行结果

![屏幕截图 2026-03-31 130842.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20130842.png)

## 2.使用OpenAI 形式访问 ollama ⼤模型 API

### 2.1代码部分

```
from openai import OpenAI

# 加载本地的大模型服务
api_key = 'ollama'
base_url = 'http://localhost:11434/v1'
client = OpenAI(api_key=api_key, base_url=base_url)

# 方式1：流式输出（逐字/逐词打印，最终连成完整句子）
response = client.chat.completions.create(
    model='qwen2.5:0.5b',
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "成都东软学院在哪里"},
    ],
    max_tokens=150,
    temperature=0.7,
    stream=True
)

# 逐块打印返回结果，过滤掉 None 的情况
for chunk in response:
    content = chunk.choices[0].delta.content
    if content is not None:
        print(content, end='', flush=True)  # end='' 避免自动换行，flush=True 实时输出
print()  # 最后补一个换行

# --- 分割线 ---
print("\n" + "-"*50 + "\n")

# 方式2：非流式输出（一次性拿到完整结果，再按行打印）
response = client.chat.completions.create(
    model='qwen2.5:0.5b',
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "你好"},
    ],
    max_tokens=150,
    temperature=0.7,
    stream=False
)

# 拿到完整文本后，按行打印
full_text = response.choices[0].message.content
for line in full_text.split('\n'):
    if line.strip():  # 过滤空行
        print(line)
```

### 2.2运行的结果

![屏幕截图 2026-03-31 131314.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20131314.png)![image-20260331131318349](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331131318349.png)

##  3.对话机器⼈ fastapi( 后端 )

### 3.1fastapi 介绍

#### FastAPI  是⼀个⽤于构建 API 的现代化、快速（⾼性能）的 Web 框架，使⽤ Python 3.7+ 的标准类型提⽰。它的性能媲 美 Node.js 和 Go ，是基于 Python 的框架中最快的之⼀。

### 3.2主要特点

#### ⾼性能：与 Starlette 、 Pydantic 等框架深度集成，性能优异。 

#### 简洁明了：基于类型提⽰（ Type Hints ），使得代码更加简洁且具备良好的可读性。 

#### ⾃动⽣成⽂档：⾃动⽣成 Swagger UI 和 ReDoc ⽂档，⽅便开发者查看和测试 API 。

####  异步⽀持：原⽣⽀持 Python 的 async 和 await ，适合处理异步任务。

### 3.3代码部分

```
from fastapi import FastAPI, Body
from openai import AsyncOpenAI
from typing import List
from fastapi.responses import StreamingResponse

# 初始化FastAPI应用
app = FastAPI()

# 初始化OpenAI异步客户端（对接本地Ollama服务）
api_key = 'ollama'  # Ollama无需真实密钥，任意字符串即可
base_url = 'http://localhost:11434/v1'  # Ollama默认端口
aclient = AsyncOpenAI(api_key=api_key, base_url=base_url)

# 初始化对话列表，用于临时存储上下文
messages = []

# 定义聊天接口，POST请求，路径/chat
@app.post("/chat")
async def chat(
    query: str = Body(..., description="用户输入"),
    sys_prompt: str = Body("你是一个有用的助手。", description="系统提示词"),
    history: List = Body([], description="历史对话"),
    history_len: int = Body(1, description="保留历史对话的轮数"),
    temperature: float = Body(0.5, description="LLM采样温度"),
    top_p: float = Body(0.5, description="LLM采样概率"),
    max_tokens: int = Body(None, description="LLM最大token数量")
):
    global messages
    # 控制历史记录长度，只保留最新的N轮
    if history_len > 0:
        history = history[-2 * history_len:]  # 一轮对话包含user+assistant，所以×2
    # 清空并重新构建消息列表（系统提示+历史+当前查询）
    messages.clear()
    messages.append({"role": "system", "content": sys_prompt})
    messages.extend(history)
    messages.append({"role": "user", "content": query})

    # 向Ollama发送流式请求
    response = await aclient.chat.completions.create(
        model="qwen2.5:0.5b",  # 必须和Ollama的模型名完全一致
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=True
    )

    # 流式生成响应内容
    async def generate_response():
        async for chunk in response:
            chunk_msg = chunk.choices[0].delta.content
            if chunk_msg:  # 过滤空内容，避免打印None
                yield chunk_msg

    # 返回流式响应，媒体类型为纯文本
    return StreamingResponse(generate_response(), media_type="text/plain")

# 主函数，启动服务
if __name__ == "__main__":
    import uvicorn
    # 监听本地所有地址，端口6066（文档默认），日志级别info
    uvicorn.run(app, host="0.0.0.0", port=6066, log_level="info")
```

### 3.4运行结果

![屏幕截图 2026-03-31 131758.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20131758.png)![image-20260331131803936](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331131803936.png) 

## 4.对话机器⼈ streamlit （前端）

### 4.1stream 介绍

#### Streamlit  是⼀个⾮常⽅便的 Python  库，⽤来快速构建数据驱动的 Web  应⽤。在这个项⽬中， Streamlit  将⽤于展⽰ 聊天界⾯并与后端进⾏交互。

## 4.2代码部分

```
import streamlit as st
import requests

# 定义FastAPI后端的接口地址（和后端端口一致）
backend_url = "http://127.0.0.1:6066/chat"

# 页面基础配置：标题、图标、布局居中
st.set_page_config(page_title="Qwen2.5聊天机器人", page_icon="🤖", layout="centered")
st.title("🤖 Qwen2.5 本地聊天机器人")


# 定义清空聊天历史的函数
def clear_chat_history():
    st.session_state.history = []


# 侧边栏：参数调节区（按文档实现）
with st.sidebar:
    st.title("⚙️ 配置项")
    sys_prompt = st.text_input("系统提示词:", value="你是一个有用的助手。", help="定义机器人的角色/回答风格")
    history_len = st.slider("保留历史对话轮数:", min_value=1, max_value=10, value=1, step=1,
                            help="只保留最新的N轮对话，减少上下文压力")
    temperature = st.slider("采样温度temperature:", min_value=0.01, max_value=2.0, value=0.5, step=0.01,
                            help="值越高，回答越随机；值越低，回答越严谨")
    top_p = st.slider("采样概率top_p:", min_value=0.01, max_value=1.0, value=0.5, step=0.01,
                      help="和temperature配合，控制回答多样性")
    max_tokens = st.slider("最大生成token数:", min_value=256, max_value=4096, value=1024, step=8,
                           help="限制机器人回答的最大长度")
    stream = st.checkbox("流式输出", value=True, help="是否逐字打印回答，关闭则一次性输出")
    st.button("🗑️ 清空聊天历史", on_click=clear_chat_history)

# 初始化会话状态的聊天历史，避免刷新丢失
if "history" not in st.session_state:
    st.session_state.history = []

# 显示历史聊天记录（按角色区分样式）
for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 聊天输入框：海象运算符判断是否有输入
if prompt := st.chat_input("请输入你的问题..."):
    # 显示用户输入的消息
    with st.chat_message("user"):
        st.markdown(prompt)

    # 构建向后端发送的请求数据（和后端接口参数一一对应）
    request_data = {
        "query": prompt,
        "sys_prompt": sys_prompt,
        "history_len": history_len,
        "history": st.session_state.history,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens
    }

    # 向后端发送POST请求，开启流式响应
    response = requests.post(backend_url, json=request_data, stream=True)

    # 处理后端响应
    if response.status_code == 200:
        chunks = ""  # 累积流式返回的内容
        # 显示机器人的回答容器
        with st.chat_message("assistant"):
            assistant_text = st.markdown("")  # 空的markdown容器，用于实时更新
            # 逐块读取流式响应
            if stream:
                for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                    chunks += chunk
                    assistant_text.markdown(chunks)  # 实时更新回答
            else:
                # 非流式：一次性读取并显示
                for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                    chunks += chunk
                assistant_text.markdown(chunks)
        # 将本次对话添加到历史记录，用于上下文记忆
        st.session_state.history.append({"role": "user", "content": prompt})
        st.session_state.history.append({"role": "assistant", "content": chunks})
    else:
        # 接口请求失败的提示
        with st.chat_message("assistant"):
            st.markdown(f"❌ 服务请求失败，状态码：{response.status_code}，请检查后端是否启动！")
```

### 4.3运行结果

![屏幕截图 2026-03-31 132430.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20132430.png)![image-20260331132434152](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331132434152.png)

## 5.对话机器⼈ gradio

### 5.1gradio 介绍

#### Gradio  是⼀个简单易⽤的 Python  库，能够帮助开发者快速搭建⽤⼾友好的 Web  应⽤，特别适合⽤于机器学习模型 的展⽰。本课程将使⽤ Gradio  来搭建⼀个可以与 FastAPI  后端交互的对话机器⼈.

### 5.2gradio 核⼼组件

#### Gradio Blocks ：⽤于组织界⾯布局的容器。 

#### Slider ：⽤于调整⽣成参数，如 temperature  和 top_p 。 Textbox ：⽤⼾输⼊对话的地⽅。

#### Button ：发送⽤⼾输⼊或清空历史记录。

#### Chatbot ：⽤于显⽰对话历史的组件

### 5.3代码部分

```
# import gradio as gr
# import requests
#
# # 定义后台的fastapi的URL
# backend_url = "http://127.0.0.1:6066/chat"
#
# def chat_with_backend(prompt, history, sys_prompt, history_len, temperature, top_p,
# max_tokens, stream):
#     # history:["role": "user", "metadata":{'title':None},"content":"xxxx"],去掉metadata字段
#     history_none_meatdata = [{"role": h.get("role"), "content": h.get("content")} for h in
#     history]
#     # print(history)
#     # 构建请求的数据
#     data = {
#         "query": prompt,
#         "sys_prompt": sys_prompt,
#         "history": history_none_meatdata,
#         "history_len": history_len,
#         "temperature": temperature,
#         "top_p": top_p,
#         "max_tokens": max_tokens
#     }
#     response = requests.post(backend_url, json=data, stream=True)
#     if response.status_code == 200:
#         chunks = ""
#         if stream:
#             for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
#                 chunks += chunk
#                 yield chunks
#         else:
#             for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
#                 chunks += chunk
#                 yield chunks
#
# # 使用gr.Blocks创建一个块,并设置可以填充高度和宽度
# with gr.Blocks(fill_width=True, fill_height=True) as demo:
#     # 创建一个标签页
#     with gr.Tab("🤖 聊天机器人"):
#         # 添加标题
#         gr.Markdown("## 🤖 聊天机器人")
#         # 创建一个行布局
#         with gr.Row():
#             # 创一个左侧的列布局
#             with gr.Column(scale=1, variant="panel") as sidebar_left:
#                 sys_prompt = gr.Textbox(label="系统提示词", value="You are a helpful assistant")
#                 history_len = gr.Slider(minimum=1, maximum=10, value=1, label="保留历史对话的数量")
#                 temperature = gr.Slider(minimum=0.01, maximum=2.0, value=0.5, step=0.01,
#                 label="temperature")
#                 top_p = gr.Slider(minimum=0.01, maximum=1.0, value=0.5, step=0.01,
#                 label="top_p")
#                 max_tokens = gr.Slider(minimum=512, maximum=4096, value=1024, step=8,
#                 label="max_tokens")
#                 stream = gr.Checkbox(label="stream", value=True)
#             # 创建右侧的列布局,设置比例为10
#             with gr.Column(scale=10) as main:
#                 # 创建聊天机器人的聊天界面,高度为500px
#                 chatbot = gr.Chatbot(type="messages", height=500)
#                 # 创建chatinterface, 用于处理聊天的逻辑
#                 gr.ChatInterface(fn=chat_with_backend,
#                                 type="messages",
#                                 chatbot=chatbot,
#                                 additional_inputs=[
#                                     sys_prompt,
#                                     history_len,
#                                     temperature,
#                                     top_p,
#                                     max_tokens,
#                                     stream
#                                 ])
#
# demo.launch()

import gradio as gr
import requests

# 定义后台的fastapi的URL
backend_url = "http://127.0.0.1:6066/chat"


def chat_with_backend(prompt, history, sys_prompt, history_len, temperature, top_p, max_tokens, stream):
    # ✅ 修复：将 Gradio 的 [[user, assistant], ...] 格式转为后端需要的 [{"role":..., "content":...}]
    history_formatted = []
    for h in history:
        if len(h) == 2:
            user_msg, assistant_msg = h
            if user_msg:
                history_formatted.append({"role": "user", "content": user_msg})
            if assistant_msg:
                history_formatted.append({"role": "assistant", "content": assistant_msg})

    # 构建请求数据
    data = {
        "query": prompt,
        "sys_prompt": sys_prompt,
        "history": history_formatted,
        "history_len": history_len,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens
    }

    response = requests.post(backend_url, json=data, stream=True)
    if response.status_code == 200:
        chunks = ""
        if stream:
            for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                chunks += chunk
                yield chunks
        else:
            for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                chunks += chunk
                yield chunks


# 界面
with gr.Blocks() as demo:
    gr.Markdown("## 🤖 聊天机器人")

    with gr.Row():
        with gr.Column(scale=1):
            sys_prompt = gr.Textbox(label="系统提示词", value="You are a helpful assistant")
            history_len = gr.Slider(minimum=1, maximum=10, value=1, label="保留历史对话数量")
            temperature = gr.Slider(minimum=0.01, maximum=2.0, value=0.5, step=0.01, label="temperature")
            top_p = gr.Slider(minimum=0.01, maximum=1.0, value=0.5, step=0.01, label="top_p")
            max_tokens = gr.Slider(minimum=512, maximum=4096, value=1024, step=8, label="max_tokens")
            stream = gr.Checkbox(label="stream", value=True)

        with gr.Column(scale=4):
            chatbot = gr.Chatbot(height=500)
            # ✅ 修复：使用 ChatInterface 兼容新版 Gradio
            gr.ChatInterface(
                fn=chat_with_backend,
                chatbot=chatbot,
                additional_inputs=[sys_prompt, history_len, temperature, top_p, max_tokens, stream]
            )

demo.launch()
```

### 5.4运行结果

![屏幕截图 2026-03-31 132837.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20132837.png)![image-20260331132841178](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331132841178.png)

## 6.Langchain-chain 链

### 6.1chain （链）介绍

#### 在 Langchain 中， “ 链 ” （ Chains ）指的是⼀个概念上的组件或模块，它能够处理输⼊并产⽣输出。这个概念类似于编程 中的函数或者⼯作流中的步骤，其中每个链都可以执⾏特定的任务，如⽂本⽣成、问答、翻译等。链条的设计⽬的是 为了提供⼀种⽅式来组织和连接不同的⾃然语⾔处理（ NLP ）任务，使得这些任务可以以有序的⽅式相互作⽤，从⽽ 构建出更加复杂的 AI 应⽤。

### 6.2简单链（内置的链）

- #### LLMchain  是⼀个简单的链， LLMChain  由 PromptTemplate  和  语⾔模型（ LLM 或聊天模型）  组成。

### 6.2.1代码部分

```
from langchain.chains.llm import LLMChain
from langchain.prompts.chat import SystemMessagePromptTemplate, HumanMessagePromptTemplate,ChatPromptTemplate
from langchain_openai import ChatOpenAI
# 创建一个系统消息，用于定义机器人的角色
system_message = SystemMessagePromptTemplate.from_template(
"You are a helpful assistant."
)
# 创建一个人类消息，用于接收用户的输入
human_message = HumanMessagePromptTemplate.from_template(
"{user_question}"
)
# 将这些模板结合成一个完整的聊天提示
chat_prompt = ChatPromptTemplate.from_messages([
system_message,
human_message,
])
# 使用 OpenAI API 的 ChatOpenAI 模型
chat_model = ChatOpenAI(
openai_api_key="ollama", # ollama兼容OpenAI API的格式
base_url="http://localhost:11434/v1",
model="qwen2.5:0.5b"
)
chain = chat_prompt | chat_model
# 测试链
response = chain.invoke({"user_question": "成都东软学院在哪里"})
print(response.content)
```

### 6.2.2运行结果

![屏幕截图 2026-03-31 134025.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20134025.png)## ![image-20260331134030988](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331134030988.png) 6.3检索链 RetrievalQA

- #### 介绍：检索链是 Langchain 中的⼀种特殊类型的链，主要⽤于从⼤量的⽂档数据集中检索相关信息，并且通常与向量数据库 （如 Chroma 、 Pinecone 、 Faiss 等）结合使⽤。 检索链可以帮助我们在处理如知识库查询、⽂档搜索等场景时，更有效地找到相关的⽂档⽚段，并且利⽤这些⽂档⽚ 段来⽣成准确的回答。

- ####   检索增强（ RAG ）：检索增强是指将检索技术与⽣成式模型相结合的⼀种⽅法。 在传统的⽣成式模型中，所有的知识都是基于模型在训练阶段学到的信息。⽽在 RAG 中，当模型接收到⼀个查询时， 它不仅依赖于⾃⾝的知识，还会从外部数据源（如⽂档、数据库或其他形式的知识库）检索相关信息来辅助⽣成答 案。这种⽅法特别适⽤于需要提供精确信息的场景，⽐如法律咨询、医疗诊断等领域。![屏幕截图 2026-03-31 134408.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20134408.png)![image-20260331134423993](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331134423993.png)

- #### 词嵌⼊ Embedding：词嵌⼊是⾃然语⾔处理（ NLP ）领域的⼀个重要概念，指的是将⽂本中的词汇或短语映射到多维向量空间的技术。 这些向量不仅捕捉了词语的意义，还反映了词语之间的语义关系。在检索增强的上下⽂中，词嵌⼊⽤于将⽂档转换成 向量形式，以便能够进⾏⾼效的相似度⽐较。 向量数据库存储这些向量，并且可以快速地根据新的查询向量来检索出最相似的⽂档。

### 6.3.1代码部分

- #### ⾸先需要创建⼀个向量存储，通常涉及到将⽂档转换成嵌⼊向量，并存储到数据库中。

```
# # 魔搭下载Embedding模型
# from modelscope.hub.snapshot_download import snapshot_download
# emb_model_dir = snapshot_download('AI-ModelScope/bge-large-zh-v1.5',cache_dir='models')
```

```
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
```

### 6.3.2运行结果

![屏幕截图 2026-03-31 134853.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20134853.png)![image-20260331134858212](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331134858212.png)

### 6.3.3前后端交互流程图（FastAPI + Streamlit）

![屏幕截图 2026-03-31 140928.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20140928.png)![image-20260331140931615](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331140931615.png)

## 6.4完成⼀个成语接龙

### 6.4.1 成语收集及规则

#### 我收集了200个成语用于测试。

#### 规则：① 你先开始

#### ② 轮流接龙

#### ③ 必须用文档里的成语

#### ④ 输入【quit】或【认输】可直接结束游戏

#### ⑤ 接不上 = 输

 ### 6.4.2代码部分

```
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import re

# --------------------------
# 1. 从文档加载所有成语
# --------------------------
def load_idioms_from_doc(doc_path="chengyu.txt"):
    loader = TextLoader(doc_path, encoding='utf-8')
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(docs)

    full_text = "\n".join([chunk.page_content for chunk in chunks])
    idiom_pattern = re.compile(r'[\u4e00-\u9fa5]{4}')
    all_candidates = idiom_pattern.findall(full_text)

    idioms = list(set(all_candidates))
    idioms = [idiom for idiom in idioms if len(idiom) == 4]
    return idioms

# --------------------------
# 2. 模型初始化
# --------------------------
llm = ChatOpenAI(
    openai_api_key="ollama",
    base_url="http://localhost:11434/v1",
    model="qwen2.5:0.5b"
)

# --------------------------
# 3. 人机对战成语接龙（支持主动结束）
# --------------------------
def idiom_vs_bot_game():
    doc_idioms = load_idioms_from_doc()
    if not doc_idioms:
        print("❌ 文档中没有成语！")
        return

    used_idioms = []
    print("=" * 50)
    print("🎮 成语接龙游戏开始！规则：")
    print("① 你先开始")
    print("② 轮流接龙")
    print("③ 必须用文档里的成语")
    print("④ 输入【quit】或【认输】可直接结束游戏")
    print("⑤ 接不上 = 输")
    print("=" * 50)

    # 👉 用户先出第一个成语
    while True:
        user_first = input("\n✏️ 请你先出第一个成语：").strip()
        # 主动结束判断
        if user_first.lower() in ["quit", "认输", "结束"]:
            print("\n🏃 你主动结束了游戏！")
            return
        if user_first not in doc_idioms:
            print(f"❌ 成语【{user_first}】不在文档里，请重新输入！")
        else:
            current_idiom = user_first
            used_idioms.append(current_idiom)
            print(f"✅ 你：{current_idiom}")
            break

    # 开始循环对战
    while True:
        last_char = current_idiom[-1]

        # =============== AI 的回合 ===============
        print(f"\n🤖 正在查找以【{last_char}】开头的成语...")

        candidates = [
            idiom for idiom in doc_idioms
            if idiom.startswith(last_char) and idiom not in used_idioms
        ]

        if not candidates:
            print(f"\n🏆 你赢了！AI 找不到以【{last_char}】开头的成语！")
            print(f"📜 接龙记录：{' → '.join(used_idioms)}")
            return

        # AI 选一个
        bot_idiom = candidates[0]
        used_idioms.append(bot_idiom)
        current_idiom = bot_idiom
        print(f"🤖 AI：{bot_idiom}")

        last_char = current_idiom[-1]

        # =============== 你的回合 ===============
        while True:
            user_input = input(f"\n✏️ 请接【{last_char}】（输入quit/认输结束游戏）：").strip()

            # ✅ 新增：主动结束游戏
            if user_input.lower() in ["quit", "认输", "结束"]:
                print(f"\n🏃 你主动认输了！游戏结束。")
                print(f"📜 接龙记录：{' → '.join(used_idioms)}")
                return

            # 检查是否在文档里
            if user_input not in doc_idioms:
                print(f"❌ 错误：【{user_input}】不在文档里！请重新输入！")
                continue

            # 检查是否接龙正确
            if not user_input.startswith(last_char):
                print(f"❌ 错误：必须以【{last_char}】开头！")
                continue

            # 检查是否用过
            if user_input in used_idioms:
                print(f"❌ 错误：【{user_input}】已经用过！")
                continue

            # 合法
            used_idioms.append(user_input)
            current_idiom = user_input
            print(f"✅ 你：{current_idiom}")
            break

# --------------------------
# 启动游戏
# --------------------------
if __name__ == "__main__":
    idiom_vs_bot_game()
```

### 6.4.3 运行结果

![屏幕截图 2026-03-31 135325.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20135325.png)![image-20260331135327680](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331135327680.png)

### 6.4.4成语接龙 Agent 执行流程

![屏幕截图 2026-03-31 141029.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-31%20141029.png)![image-20260331141033289](C:\Users\21375\AppData\Roaming\Typora\typora-user-images\image-20260331141033289.png)