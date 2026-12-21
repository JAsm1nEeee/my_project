"""
    文档向量化与存储：core/vector_store.py
"""
from base.config import config
from base.logger import logger
import os
# 导入 BGE-M3 嵌入函数，用于生成文档和查询的向量表示
from milvus_model.hybrid import BGEM3EmbeddingFunction
# 导入 Milvus 相关类，用于操作向量数据库
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
# 导入 Document 类，用于创建文档对象
from langchain_core.documents import Document
# 导入 CrossEncoder，用于重排序和 NLI 判断
from sentence_transformers import CrossEncoder
# 导入 hashlib 模块，用于生成唯一 ID 的哈希值
import hashlib


# # 定义 VectorStore 类，封装向量存储和检索功能
class VectorStore:
    # 初始化方法，设置向量存储的基本参数
    def __init__(self,
                 collection_name=config.MILVUS_COLLECTION_NAME,
                 host=config.MILVUS_HOST,
                 port=config.MILVUS_PORT,
                 database=config.MILVUS_DATABASE_NAME):
        # 设置 Milvus 集合名称
        self.collection_name = collection_name
        # 设置 Milvus 主机地址
        self.host = host
        # 设置 Milvus 端口号
        self.port = port
        # 设置 Milvus 数据库名称
        self.database = database
        # 重排序 模型路径
        rerank_model_path = os.path.join(config.MODELS_DIR, 'bge-reranker-large')
        # device代表设备： mps:m1系列的mac/ cpu: cpu / cuda: nvidia的gpu。和操作系统无关
        # 初始化 BGE-Reranker 模型，用于重排序检索结果
        self.reranker = CrossEncoder(rerank_model_path, device='cpu')
        # bge-m3 模型路径
        bge_m3_model_path = os.path.join(config.MODELS_DIR, 'bge-m3')
        # 初始化 BGE-M3 嵌入函数，使用 CPU 设备，不启用 FP16
        self.embedding_function = BGEM3EmbeddingFunction(
            model_name_or_path=bge_m3_model_path,
            # 在CPU上，FP32往往更稳定、兼容性更好。关闭FP16以保证检索和排序的准确性。
            use_f16=False,
            device='cpu'
        )
        # 获取稠密向量的维度 1024
        self.dense_dim = self.embedding_function.dim["dense"]
        # 初始化 Milvus 客户端，连接到指定主机和数据库
        self.client = MilvusClient(uri=f'http://{self.host}:{self.port}', db_name=self.database)
        # 调用方法创建或加载 Milvus 集合
        self._create_or_load_collection()

    # 定义私有方法，创建或加载 Milvus 集合
    def _create_or_load_collection(self):
        # 检查指定集合是否已存在
        if not self.client.has_collection(self.collection_name):
            # 创建集合 Schema，禁用自动 ID，启用动态字段
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            # 添加 ID 字段，作为主键，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            # 添加子块文本字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            # 添加稠密向量字段，FLOAT_VECTOR 类型，维度由嵌入函数指定
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            # 添加稀疏向量字段，SPARSE_FLOAT_VECTOR 类型
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            # 添加子块 ID 字段，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="child_id", datatype=DataType.VARCHAR, max_length=100)
            # 添加父块 ID 字段，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            # 添加父块内容字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            # 添加学科类别字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            # 添加时间戳字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)
            # 创建索引参数对象
            index_params = self.client.prepare_index_params()
            # 为稠密向量字段添加 IVF_FLAT 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128}
            )
            # 为稀疏向量字段添加 SPARSE_INVERTED_INDEX 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                # 丢弃权值最小的 20% 的维度（只保留权值较大的 80%）
                params={"drop_ratio_build": 0.2}
            )

            # 创建 Milvus 集合，应用定义的 Schema 和索引参数
            self.client.create_collection(collection_name=self.collection_name, schema=schema,
                                          index_params=index_params)
            # 记录创建集合的日志
            logger.info(f"已创建集合 {self.collection_name}")
        # 如果集合已存在
        else:
            # 记录加载集合的日志
            logger.info(f"已加载集合 {self.collection_name}")
        # 将集合加载到内存，确保可立即查询
        self.client.load_collection(self.collection_name)

    # 定义方法，存储文档到向量数据库
    def add_documents(self, documents):
        # 用户存储插入到collection中实体列表数据
        data = []
        # 提取文档内容
        texts = [doc.page_content for doc in documents]
        # BGM-M3 生成嵌入【向量化】
        embeddings = self.embedding_function(texts)
        for i, doc in enumerate(documents):
            # 获取稀疏向量
            sparse_vector = self._get_sparse_vector(embeddings, i)
            # 构建数据记录
            data.append({
                "id": hashlib.md5(doc.metadata['id'].encode('utf-8')).hexdigest(),
                "text": doc.page_content,
                "dense_vector": embeddings['dense'][i],
                "sparse_vector": sparse_vector,
                "child_id": doc.metadata['id'],
                "parent_id": doc.metadata['parent_id'],
                "parent_content": doc.metadata['parent_content'],
                "source": doc.metadata['source'],
                "timestamp": doc.metadata['timestamp']
            })
        # 插入到向量数据库
        if data:
            self.client.upsert(collection_name=self.collection_name, data=data)
            logger.info(f"存储 {len(data)} 个文档到向量数据库...")
        else:
            logger.warning("没有加载到数据")

    def _get_sparse_vector(self, embeddings, i):
        """获取稀疏向量"""
        sparse_vector = {}
        try:
            # 新版本 milvus-model 使用 coo_array 格式
            row = embeddings["sparse"][i]
            # 获取非零元素的列索引数组
            if hasattr(row, 'col'):  # coo_array 格式，新版Milvus
                indices = row.col
            else:  # csr_matrix 格式
                indices = row.indices
        except Exception as e:
            # 兼容旧版本 milvus-model
            row = embeddings["sparse"].getrow(0)
            indices = row.indices
        values = row.data
        for idx, value in zip(indices, values):
            sparse_vector[idx] = value
        return sparse_vector

    # 定义方法，执行混合检索并重排序
    def hybrid_search_with_rerank(self, query, k=config.RETRIEVAL_K, source_filter=None):
        """
            混合检索并重排序
            query：用户问题
            k：混合检索后返回的K个文档
            source_filter：过滤条件，例如学科类别
        """
        logger.info(f'执行混合检索并重排序...query:{query}, k:{k}, source_filter:{source_filter}')
        # BGM-M3 生成嵌入【向量化】
        embeddings = self.embedding_function([query])
        # 获取稠密向量
        dense_query_vector = embeddings['dense'][0]
        # 获取稀疏向量
        sparse_query_vector = self._get_sparse_vector(embeddings, 0)
        # 构建稠密向量搜索条件
        expr_str = f"source == '{source_filter}'" if source_filter else ""
        # 第一个搜索AnnSearchRequest
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            expr=expr_str
        )
        # 第一个搜索AnnSearchRequest
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=k,
            expr=expr_str
        )
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],   # 搜索条件
            ranker=WeightedRanker(1.0, 0.7),  # 粗排
            limit=k,  # 返回文档个数
            # 输出字段
            output_fields=["id", "text", "child_id", "parent_id", "parent_content", "source", "timestamp"]
        )[0]
        logger.info(f"去重前检索文档数量：{len(results)}")
        # 没检索到数据
        if not results or len(results) == 0:
            return []
        # 将 results 转成 list[doc]
        docs = [self._doc_from_hit(hit['entity']) for hit in results]
        # logger.info(docs)
        # 去重后父文档
        parent_docs = self._get_unique_parent_docs(docs)
        logger.info(f"去重后文档数量：{len(parent_docs)}")
        # 文档小于2个，就直接返回了
        if len(parent_docs) < 2:
            return parent_docs[:config.CANDIDATE_M]
        # 重排序（精排）
        pairs = [[query, doc.page_content] for doc in parent_docs]
        scores = self.reranker.predict(pairs)
        # 重排序后的父文档
        rank_parent_docs = [doc for _, doc in sorted(zip(scores, parent_docs), reverse=True)]
        return rank_parent_docs[:config.CANDIDATE_M]

    # 定义私有方法，从 Milvus 查询结果转换成创建 Document 对象
    def _doc_from_hit(self, hit):
        return Document(
            page_content=hit['text'],
            metadata={
                "id": hit['id'],
                "parent_id": hit['parent_id'],
                "parent_content": hit['parent_content'],   # 这个是必须的，其他是可选的
                "source": hit['source'],
                "timestamp": hit['timestamp']
            }
        )

    # 定义私有方法，从子块中提取去重的父文档，里面只有内容
    def _get_unique_parent_docs(self, child_chunks):
        # 天然去重 set()
        parent_contents = set()
        for chunk in child_chunks:
            parent_contents.add(chunk.metadata.get('parent_content', chunk.page_content))
        # 父文档
        return [Document(page_content=content) for content in parent_contents]


# 测试
if __name__ == '__main__':
    vector_store = VectorStore()
    from document_processor import process_documents
    # docs = process_documents(config.DATA_DIR + "/ai_data")
    # vector_store.add_documents(docs)

    vector_store.hybrid_search_with_rerank(query="七天无理由退货的条件是什么?", k=5, source_filter='after_sale')
