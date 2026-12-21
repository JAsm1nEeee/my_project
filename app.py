"""
    FastAPI接口
"""
from fastapi import FastAPI, WebSocket, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect
import os
from pydantic import BaseModel
import asyncio
import json
import uuid
from typing import Optional
import time
import re

from base.config import config
# 导入现有的系统
from new_main import IntegratedQASystem

# 创建应用实例
app = FastAPI(title="电商客服问答系统API", description="集成MySQL和RAG的电商智能客服系统")

# 配置CORS，允许前端访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该限制为特定域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 创建静态文件目录
os.makedirs("static", exist_ok=True)

# 创建全局QA系统实例
qa_system = IntegratedQASystem()

# 定义日常问候用语模式和回复
GREETING_PATTERNS = [
    {
        "pattern": r"^(你好|您好|hi|Hi|hello|Hello)",
        "response": "您好！我是智能客服小E，专注为您解答购物相关问题，很高兴为您服务！"
    },
    {
        "pattern": r"^(你是谁|您是谁|你叫什么|你的名字|who are you)",
        "response": "我是智能客服小E，您的专属购物助手，可以帮您解答商品、物流、售后、支付和优惠活动等问题！"
    },
    {
        "pattern": r"^(在吗|在不在|有人吗|在不)",
        "response": "我在！我是智能客服小E，随时为您服务，请问有什么可以帮您？"
    },
    {
        "pattern": r"^(干嘛呢|你在干嘛|做什么)",
        "response": "我正在待命，随时为您解答购物相关的问题！请问有什么我可以帮您的？"
    }
]


# 定义请求模型，前端给我的
class QueryRequest(BaseModel):
    query: str  # 问题
    source_filter: Optional[str] = None  # 业务分类过滤条件
    session_id: Optional[str] = None  # 会话ID


# 定义响应模型，我给前端的
class QueryResponse(BaseModel):
    answer: str  # 答案
    is_streaming: bool   # 是否为流式
    session_id: str   # 会话ID
    processing_time: float   # 处理时间


# 添加静态文件服务
app.mount("/static", StaticFiles(directory="static"), name="static")


# 根路径重定向到index.html
@app.get("/")
async def read_root():
    return FileResponse("static/index.html")


# 创建新会话
@app.post("/api/create_session")
async def create_session():
    session_id = str(uuid.uuid4())
    return {"session_id": session_id}


# 查询历史消息
@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    try:
        history = qa_system.get_session_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {str(e)}")


# 清除历史消息
@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    success = qa_system.clear_session_history(session_id)
    if success:
        return {"status": "success", "message": "历史记录已清除"}
    else:
        raise HTTPException(status_code=500, detail="清除历史记录失败")


# 检查是否为日常问候用语并返回模板回复
def check_greeting(query: str) -> Optional[str]:
    query_text = query.strip()
    for pattern_info in GREETING_PATTERNS:
        if re.match(pattern_info["pattern"], query_text, re.IGNORECASE):
            return pattern_info["response"]
    return None

"""
    API接口四要素：
        请求URL：/api/query
        请求方式：post
        请求参数：
            {
                "query": "支持七天无理由退货吗？",
                "source_filter": "after_sale",
                "session_id": "a7ccd3a0-ad4b-46eb-857c-449a5d119cff"
            }  
        响应数据：
            {
                "answer": "您好，本店商品支持七天无理由退货（定制类、生鲜、贴身用品等特殊商品除外），商品需保持完好不影响二次销售，退货运费由买家承担，质量问题退货由我们承担运费。",
                "is_streaming": false,
                "session_id": "a7ccd3a0-ad4b-46eb-857c-449a5d119cff",
                "processing_time": 0.02270221710205078
            }          
"""
# 非流式查询接口
@app.post("/api/query")
async def query(request: QueryRequest):
    print("222222222222222222")
    start_time = time.time()
    session_id = request.session_id or str(uuid.uuid4())

    # 检查是否为日常问候
    greeting_response = check_greeting(request.query)
    if greeting_response:
        return {
            "answer": greeting_response,
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }

    # 判断是否需要流式处理（基于 need_rag）
    query_result = qa_system.query(request.query, request.source_filter, session_id)
    print(f"111--->query:{request.query}, source_filter:{request.source_filter}")
    
    first_chunk = next(query_result, None)
    if first_chunk is None:
        return {
            "answer": "未找到答案",
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }
    
    answer, is_complete = first_chunk
    
    if is_complete:
        return {
            "answer": answer,
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }
    else:
        return {
            "answer": "请使用WebSocket接口获取流式响应",
            "is_streaming": True,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }


# 流式查询WebSocket接口
@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            # 接收消息
            data = await websocket.receive_text()
            request_data = json.loads(data)

            query = request_data.get("query")
            source_filter = request_data.get("source_filter")
            session_id = request_data.get("session_id", str(uuid.uuid4()))

            start_time = time.time()

            # 发送开始标志
            if websocket.client_state == websocket.client_state.CONNECTED:
                await websocket.send_json({
                    "type": "start",
                    "session_id": session_id
                })

            # 检查是否为日常问候
            greeting_response = check_greeting(query)
            if greeting_response:
                if websocket.client_state == websocket.client_state.CONNECTED:
                    await websocket.send_json({
                        "type": "token",
                        "token": greeting_response,
                        "session_id": session_id
                    })
                    await websocket.send_json({
                        "type": "end",
                        "session_id": session_id,
                        "is_complete": True,
                        "processing_time": time.time() - start_time
                    })
                break

            # 调用QA系统进行查询，流式返回结果
            collected_answer = ""
            for token, is_complete in qa_system.query(query, source_filter=source_filter, session_id=session_id):
                collected_answer += token

                if is_complete and not collected_answer:
                    if websocket.client_state == websocket.client_state.CONNECTED:
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                    break

                if token and websocket.client_state == websocket.client_state.CONNECTED:
                    await websocket.send_json({
                        "type": "token",
                        "token": token,
                        "session_id": session_id
                    })

                if is_complete:
                    if websocket.client_state == websocket.client_state.CONNECTED:
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                    break

                await asyncio.sleep(0.01)

    except WebSocketDisconnect as e:
        print(f"WebSocket disconnected: code={e.code}, reason={e.reason}")
    except Exception as e:
        print(f"WebSocket error: {str(e)}")
        if websocket.client_state == websocket.client_state.CONNECTED:
            await websocket.send_json({
                "type": "error",
                "error": str(e)
            })
    finally:
        try:
            if websocket.client_state == websocket.client_state.CONNECTED:
                await websocket.close()
        except Exception as e:
            print(f"Error closing WebSocket: {str(e)}")


# 健康检查端点
@app.get("/health")
async def health_check():
    return {"status": "healthy"}


# 获取有效的业务分类
@app.get("/api/sources")
async def get_sources():
    return {"sources": config.VALID_SOURCES}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app=app, host="0.0.0.0", port=8080, reload=False)
    # uvicorn 相当于服务器，启动RAG的服务器   http://IP:8080