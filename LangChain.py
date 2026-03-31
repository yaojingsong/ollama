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