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