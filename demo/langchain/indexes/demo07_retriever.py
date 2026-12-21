from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

embedding = OllamaEmbeddings(model="mxbai-embed-large")

# 向量数据库已经存在，那么可以直接加载
chromaDB = Chroma(persist_directory='./chroma_db', embedding_function=embedding)

# 使用向量数据库进行查询
query = "1937年北京大学发生了什么？"
# Chroma检索
result1 = chromaDB.similarity_search(query, k=2)
print(result1)
print("=" * 100)

# 使用 as_retriever 方法返回 Retriever 对象，然后调用 invoke 方法进行查询
retriever = chromaDB.as_retriever(search_kwargs={"k": 2})
# LangChain检索
result2 = retriever.invoke(query)
print(f'result-->{result2}')