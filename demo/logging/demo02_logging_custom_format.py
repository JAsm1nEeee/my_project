import logging

# 配置日志格式
logging.basicConfig(
    level=logging.DEBUG,
    # 格式
    format='%(asctime)s - %(levelno)s - %(levelname)s - %(thread)d - %(message)s'
)

# 获取日志记录器
logger = logging.getLogger("Example2")

# 记录日志
logger.debug("调试模式已开启")
logger.info("正在处理数据")
logger.error("数据处理失败")
