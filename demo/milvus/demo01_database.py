"""
    目的：创建向量数据库
"""
from pymilvus import MilvusClient


# 定义函数
def operate_db():
    # 1. 创建连接
    client = MilvusClient(uri="http://localhost:19530")
    # 2. 获取数据库名称列表
    databases = client.list_databases()
    print(f"数据库列表：{databases}")
    # 3. 判断是否存在要创建的数据库 milvus_demo
    if "milvus_demo" not in databases:
        # 3.1 不存在，创建
        client.create_database(db_name="milvus_demo")
        print(f"创建数据库milvus_demo成功")
    else:
        # 3.2 存在，使用
        print(f"数据库milvus_demo已存在")
        client.using_database(db_name="milvus_demo")
        # print("用完了")
        # client.drop_database(db_name="milvus_demo")
    return client


# 测试
if __name__ == '__main__':
    operate_db()