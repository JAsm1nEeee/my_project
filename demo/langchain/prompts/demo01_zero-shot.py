"""
    目的：学习PromptTemplate zero-shot
    需求：我的邻居姓{lastname}，他生了个儿子，给他儿子起个名字
"""
# 1. 导入包
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# 2. 创建模型
model = OllamaLLM(model="qwen2.5:7b", base_url="http://127.0.0.1:11434")

# 3. 待补充的提示词字符串  {lastname}表示占位符
template = "我的邻居姓{lastname}，他生了儿子，给他儿子起个名字"
# 4. 通过PromptTemplate组件创建提示词模型
prompt_template = PromptTemplate(
    template=template,   # 待补充的提示词模板字符串
    input_variables=["lastname"],   # 输入变量列表,列表元素的名称必须跟占位符中的名称相同
)
# 5. 基于模板的format函数填充占位符,获取完整提示词
prompt = prompt_template.format(lastname="王")
print(f'prompt:{prompt}')

# 6. 调用大模型
result = model.invoke(prompt)
print(result)