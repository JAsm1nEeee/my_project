"""
    目的：创建collection和index
"""
from pymilvus import MilvusClient, DataType


def operate_collection():
    # 1.创建连接和数据库
    client = MilvusClient(uri="http://localhost:19530")
    # client.create_database(db_name="milvus_demo")
    client.using_database(db_name="milvus_demo")
    # 2.创建集合
    # 2.1.创建约束，字段
    # schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
    # # 3.2. 增加字段
    # schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    # # dim维度，只有向量字段有
    # schema.add_field(field_name="my_vector", datatype=DataType.FLOAT_VECTOR, dim=5)
    # schema.add_field(field_name="my_text", datatype=DataType.VARCHAR, max_length=512)
    # client.create_collection(collection_name="demo_v1", schema=schema)
    # print("demo_v1集合创建成功")

    # 3.删除集合
    # client.drop_collection(collection_name="demo_v1")

    # 查看集合状态
    result = client.get_load_state(collection_name="demo_v1")
    print(f'11 result:{result}')
    # 加载集合报错，没有索引
    client.load_collection(collection_name="demo_v1")
    result = client.get_load_state(collection_name="demo_v1")
    print(f'22 result:{result}')

def operate_collection2():
    """
        创建集合时同时创建索引
    """
    # 1.创建连接和数据库
    client = MilvusClient(uri="http://localhost:19530")
    client.create_database(db_name="milvus_demo")
    client.using_database(db_name="milvus_demo")
    # 2.创建集合
    # 2.1.创建约束，字段
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
    # 3.2. 增加字段
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    # dim维度，只有向量字段有
    schema.add_field(field_name="my_vector", datatype=DataType.FLOAT_VECTOR, dim=5)
    schema.add_field(field_name="my_text", datatype=DataType.VARCHAR, max_length=512)
    # 3.3. 增加索引
    index_params = client.prepare_index_params()
    # 创建主键索引
    index_params.add_index(field_name="id", index_type="STL_SORT", index_name="idx_id", params={})
    # 创建向量索引。当使用index_type="AUTOINDEX"的时候，不能指定metric_type和params参数
    index_params.add_index(
        field_name="my_vector",
        # index_type="AUTOINDEX",
        index_type="IVF_FLAT",
        index_name="idx_vector_my_vector",
        metric_type="IP",
        params={
            "nlist": 64,  # 指定簇数量
        }
    )
    client.create_collection(collection_name="demo_v1", schema=schema, index_params=index_params)
    print("demo_v1集合创建成功")


def operate_index():
    client = MilvusClient(uri="http://localhost:19530")
    client.using_database(db_name="milvus_demo")
    indices = client.list_indexes(collection_name="demo_v1")
    print(f"indices--->{indices}")
    index_desc = client.describe_index(collection_name="demo_v1", index_name="idx_vector_my_vector")
    print(f"index_desc--->{index_desc}")
    # 先释放集合，再删除索引时
    client.release_collection(collection_name="demo_v1")
    client.drop_index(collection_name="demo_v1", index_name="idx_vector_my_vector")


# 测试
if __name__ == '__main__':
    # operate_collection2()
    operate_index()