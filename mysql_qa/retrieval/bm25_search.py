"""
    mysql_qa 检索
"""
# 导入 BM25 算法
from rank_bm25 import BM25Okapi
# 导入数值计算库
import numpy as np
# 导入文本预处理
from mysql_qa.utils.preprocess import preprocess_text
# 导入日志
from base.logger import logger


class BM25Search:
    def __init__(self, redis_client, mysql_client):
        # 初始化 Redis 客户端
        self.redis_client = redis_client
        # 初始化 MySQL 客户端
        self.mysql_client = mysql_client
        # 初始化 BM25 模型
        self.bm25 = None
        # 初始化问题分词后列表
        self.questions = None
        # 初始化原始问题列表
        self.original_questions = None
        # 加载数据
        self._load_data()

    def _load_data(self):
        """
            加载MySQL中的数据，同步到Redis（原始问题、问题分词后列表），基于分词后列表初始化BM25模型
        """
        # 定义Redis的key
        original_key = "qa_original_questions"
        tokenized_key = "qa_tokenized_questions"
        # 从Redis获取数据
        self.original_questions = self.redis_client.get_data(original_key)
        tokenized_questions = self.redis_client.get_data(tokenized_key)
        # 没有，写入
        if not self.original_questions or not tokenized_questions:
            # 查询数据库，同步到Redis
            self.original_questions = self.mysql_client.fetch_questions()
            # mysql中有，写入
            if not self.original_questions:
                logger.info("MySQL中没有问题数据")
                return
            # Jieba分词问题列表
            tokenized_questions = [preprocess_text(q[0]) for q in self.original_questions]
            # 写入原始问题列表
            self.redis_client.set_data(original_key, [q[0] for q in self.original_questions])
            # 写入分词后的问题列表
            self.redis_client.set_data(tokenized_key, tokenized_questions)
        # Redis中有数据，初始化BM25模型
        self.bm25 = BM25Okapi(tokenized_questions)
        logger.info("初始化成功")

    # 归一化
    def _softmax(self, scores):
        # 计算 Softmax 分数
        exp_scores = np.exp(scores - np.max(scores))
        # 返回归一化分数
        return exp_scores / exp_scores.sum()

    # 搜索查询
    # 返回值1 答案   返回值2 是否走RAG  True走RAG  False不走RAG(Redis或MySQL有答案)
    def search(self, query, threshold=0.85):
        """
            mysql_fqa核心检索，先走Redis，有返回，没有，BM25计算分值，归一化，判断>=0.85吗？从Redis中获取到原始问题，根据原始问题从MySQL找答案
        """
        if not query or not isinstance(query, str):
            # 记录无效查询
            logger.error("无效问题")
            # 返回 None 和 False
            return None, False
        try:
            # 走Redis，有返回    问题key     answer:问题
            cache_answer = self.redis_client.get_answer(query)
            if cache_answer:
                logger.info(f"从Redis中获取到的答案：{cache_answer}")
                return cache_answer, False
            # 没有，BM25计算分值，
            tokenized_query = preprocess_text(query)
            scores = self.bm25.get_scores(tokenized_query)
            # 归一化
            softmax_scores = self._softmax(scores)
            # 获取scores列表分值最分的索引
            best_idx = softmax_scores.argmax()
            # 根据索引获取分值
            best_score = softmax_scores[best_idx]
            # 判断 >= 0.85吗？数据库有
            if best_score >= threshold:
                # 根据索引获取文档
                original_question = self.original_questions[best_idx]
                answer = self.mysql_client.fetch_answer(original_question)
                if answer:
                    logger.info(f"从数据库获取答案: {query}")
                    # 写入Redis
                    self.redis_client.set_data(f"answer:{query}", answer)
                    # 返回
                    return answer, False
            # 从Redis中获取到原始问题，根据原始问题从MySQL找答案
            return None, True
        except Exception as e:
            # 记录搜索失败
            logger.error(f"搜索失败: {e}")
            # 返回 None 和 True
            return None, True
