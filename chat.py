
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