"""
    文档处理器：rag_qa/core/document_processor.py
        负责加载和分割文档
"""
import os
from base.config import config
from base.logger import logger
from datetime import datetime
from rag_qa.edu_document_loaders.edu_docloader import OCRDOCLoader
from rag_qa.edu_document_loaders.edu_imgloader import OCRIMGLoader
from rag_qa.edu_document_loaders.edu_pdfloader import OCRPDFLoader
from rag_qa.edu_document_loaders.edu_pptloader import OCRPPTLoader

from rag_qa.edu_text_spliter.edu_chinese_recursive_text_splitter import ChineseRecursiveTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader
from langchain_text_splitters import MarkdownTextSplitter

# 定义支持的文件类型及其对应的加载器字典
document_loaders = {
    # 文本文件使用 TextLoader
    ".txt": TextLoader,
    # PDF 文件使用 OCRPDFLoader
    ".pdf": OCRPDFLoader,
    # Word 文件使用 OCRDOCLoader
    ".docx": OCRDOCLoader,
    # PPT 文件使用 OCRPPTLoader
    ".ppt": OCRPPTLoader,
    # PPTX 文件使用 OCRPPTLoader
    ".pptx": OCRPPTLoader,
    # JPG 文件使用 OCRIMGLoader
    ".jpg": OCRIMGLoader,
    # PNG 文件使用 OCRIMGLoader
    ".png": OCRIMGLoader,
    # Markdown 文件使用 UnstructuredMarkdownLoader
    ".md": UnstructuredMarkdownLoader
}


# 定义函数，从指定文件夹加载多种类型的文件，并添加元数据
def load_documents_from_directory(directory_path):
    # 初始化空列表，用于存储加载后的文档
    documents = []
    # 获取支持的文件扩展名列表
    supported_extensions = document_loaders.keys()
    # 获取source
    source = os.path.basename(directory_path).replace("_data", "")
    """
        print("当前目录:", root)
        print("  子目录:", dir_names)
        print("  文件:", filenames)
    """
    # 1.遍历指定目录下所有的文件
    for root, dir_names, filenames in os.walk(directory_path):
        for filename in filenames:
            # 获取文件扩展名
            file_path = os.path.join(root, filename)
            file_extension = os.path.splitext(filename)[1].lower()
            if file_extension in supported_extensions:
                load_class = document_loaders[file_extension]
                if file_extension == '.txt':
                    # 是txt文件，需要指定字符集
                    loader = load_class(file_path, encoding='utf-8')
                else:
                    loader = load_class(file_path)
                # 加载文档，返回list
                load_docs = loader.load()
                for doc in load_docs:
                    doc.metadata['source'] = source
                    doc.metadata['file_path'] = file_path
                    doc.metadata['timestamp'] = datetime.now().isoformat()
                    documents.append(doc)
                logger.info(f"加载文档成功:{file_path}")
            else:
                logger.warning(f"不支持的文件类型:{file_extension}")
                continue
    return documents


# 处理文档并进行分层拆分，返回子块结果
def process_documents(directory_path,
                      parent_chunk_size=config.PARENT_CHUNK_SIZE,
                      child_chunk_size=config.CHILD_CHUNK_SIZE,
                      parent_chunk_overlap=config.PARENT_CHUNK_OVERLAP,
                      child_chunk_overlap=config.CHILD_CHUNK_OVERLAP):
    documents = load_documents_from_directory(directory_path)
    parent_splitter = ChineseRecursiveTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=parent_chunk_overlap)
    child_splitter = ChineseRecursiveTextSplitter(chunk_size=child_chunk_size, chunk_overlap=child_chunk_overlap)
    markdown_parent_splitter = MarkdownTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=parent_chunk_overlap)
    markdown_child_splitter = MarkdownTextSplitter(chunk_size=child_chunk_size, chunk_overlap=child_chunk_overlap)
    # 子块文档列表
    child_chunks = []
    for i, doc in enumerate(documents):
        file_extension = os.path.splitext(doc.metadata['file_path'])[1].lower()
        is_markdown = file_extension == ".md"
        parent_splitter_to_use = markdown_parent_splitter if is_markdown else parent_splitter
        child_splitter_to_use = markdown_child_splitter if is_markdown else child_splitter
        # 先进行父块分割
        parent_docs = parent_splitter_to_use.split_documents([doc])
        for j, parent_doc in enumerate(parent_docs):
            parent_doc.metadata['id'] = f"doc_{i}_parent_{j}"
            # parent_doc.metadata['parent_content'] = parent_doc.page_content
            # 分割子块
            child_docs = child_splitter_to_use.split_documents([parent_doc])
            for k, child_doc in enumerate(child_docs):
                parent_id = parent_doc.metadata['id']
                child_doc.metadata['id'] = f"{parent_id}_child_{k}"
                child_doc.metadata['parent_id'] = parent_id
                child_doc.metadata['parent_content'] = parent_doc.page_content
                child_chunks.append(child_doc)
    # 返回所有子块列表
    return child_chunks


if __name__ == "__main__":
    # chunks = load_documents_from_directory(f"{config.DATA_DIR}/product_data")
    chunks = process_documents(f"{config.DATA_DIR}/product_data")
    # print(chunks)
    for chunk in chunks:
        print(chunk)
        print("=" * 100)