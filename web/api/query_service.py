"""
查询流程的接口定义
"""
import uuid
from pathlib import Path

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, BackgroundTasks, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, RedirectResponse, StreamingResponse

from processor.query_processor.main_graph import KBQueryWorkflow
from utils.mongo_history_utils import clear_history, get_recent_messages
from utils.sse_utils import create_sse_queue, SSEEvent, push_to_session, sse_generator
from utils.task_utils import (
    update_task_status,
    add_done_task,
    get_task_result,
    set_task_result,
    get_task_status,
    get_done_task_list,
    get_running_task_list,
    TASK_STATUS_PROCESSING,
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
)
# from tool.logger import logger
# 1. 路由定义
# 既可以被 main_service 合并挂载，也可以单独启动本模块调试
router = APIRouter()

# 2. 静态页面路由
@router.get("/", include_in_schema=False)
async def index():
    """访问根路径时跳转到问答页面。"""
    return RedirectResponse(url="/chat.html")


@router.get("/chat.html")  # 对外访问地址
async def chat():
    current_dir_parent_path = Path(__file__).absolute().parent.parent
    html_path = current_dir_parent_path / "page" / "chat.html"
    # 如果不存在，抛出404异常
    if not html_path.exists():
        raise HTTPException(status_code=404, detail=f"没有查询到页面，地址为：{html_path}")
    return FileResponse(html_path)


# 定义接口接收的数据结构
class QueryRequest(BaseModel):
    """查询请求数据结构"""
    query: str = Field(..., description="查询内容")  # ...必须填写
    session_id: str = Field(None, description="会话ID")
    is_stream: bool = Field(False, description="是否流式返回")

@router.post("/query")
async def query(background_tasks: BackgroundTasks, request: QueryRequest):
    """
    1 解析参数
    2 更新任务状态
    3 调用处理流程图
    4 返回结果
    :param background_tasks:
    :param request:
    :return:
    """
    user_query = request.query
    session_id = request.session_id if request.session_id else str(uuid.uuid4())

    # 处理是不是流式返回结果
    is_stream = request.is_stream

    if is_stream:
        # 创建一个字典 存储对一个session_id : queue 结果队列
        create_sse_queue(session_id)
    # 更新任务状态
    # 当前会话id作为key! 整体装填处于运行中！
    update_task_status(session_id, TASK_STATUS_PROCESSING,is_stream)

    print("开始处理流程... 是否流式:", is_stream, f"其他参数:{user_query}, session_id:{session_id}")

    if is_stream:
        # 如果是流式，则返回一个流式响应，过程不断地推送
        # 运行执行图对象方法
        background_tasks.add_task(run_query_graph, session_id, user_query, is_stream)
        # 返回结果
        print("开始处理结果....")
        return {
            "message":"结果正在处理中...",
            "session_id":session_id
        }
    else:
        # 同步运行：放到线程池，避免阻塞事件循环（否则会卡住其他 SSE 连接）
        await run_in_threadpool(run_query_graph, session_id, user_query, is_stream)
        answer = get_task_result(session_id, "answer", "")
        error = get_task_result(session_id, "error", "")
        return {
            "message": "处理失败！" if error else "处理完成！",
            "session_id": session_id,
            "answer": answer,
            "error": error,
            "image_urls": [],
            "done_list": get_done_task_list(session_id),
        }

# 定义查询接口
def run_query_graph(session_id: str, user_query: str, is_stream: bool = True):
    """
    执行查询工作流。

    流式模式：LangGraph 每完成一个节点，就把节点进度推给 SSE，前端可展示“阶段进度”；
    非流式模式：直接返回最终状态，由 /query 同步响应。
    """
    print(f"开始流程图处理...{session_id} {user_query} {is_stream}")

    init_state = {
        "original_query": user_query,
        "session_id": session_id,
        "is_stream": is_stream
    }

    try:
        workflow = KBQueryWorkflow()
        result = workflow.run(init_state, stream=is_stream)

        if not is_stream:
            final_state = result
            update_task_status(session_id, TASK_STATUS_COMPLETED, False)
            return final_state

        # stream 模式：逐个节点推送进度（与导入流程保持一致的事件结构）
        for chunk in result:
            print(chunk)
            for node_name in chunk.keys():
                add_done_task(session_id, node_name)
                push_to_session(
                    session_id,
                    SSEEvent.PROGRESS,
                    {
                        "status": get_task_status(session_id),
                        "done_list": get_done_task_list(session_id),
                        "running_list": get_running_task_list(session_id),
                    }
                )
        update_task_status(session_id, TASK_STATUS_COMPLETED, True)
        return None
    except Exception as e:
        print(f"流程执行异常: {e}")
        set_task_result(session_id, "error", str(e))
        update_task_status(session_id, TASK_STATUS_FAILED, is_stream)
        if is_stream:
            push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})
        return None



@router.get("/stream/{session_id}")
async def stream(session_id: str, request: Request):

    print("调用流式/stream...")
    """
    sse 实时返回结果
    """
    return StreamingResponse(
        sse_generator(session_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@router.delete("/history/{session_id}")
async def clear_chat_history(session_id: str):
    """
    清空指定会话的历史记录
    """
    count = clear_history(session_id)
    return {"message": "历史会话已清空", "deleted_count": count}

@router.get("/history/{session_id}")
async def history(session_id: str, limit: int = 50):
    """
    查询当前会话历史记录
    """
    try:
        records = get_recent_messages(session_id, limit=limit)
        items = []
        for r in records:
            items.append({
                "_id": str(r.get("_id")) if r.get("_id") is not None else "",
                "session_id": r.get("session_id", ""),
                "role": r.get("role", ""),
                "text": r.get("text", ""),
                "rewritten_query": r.get("rewritten_query", ""),
                "topic_names": r.get("topic_names", []) or [],
                "image_urls": r.get("image_urls", []) or [],
                "ts": r.get("ts")
            })
        return {"session_id": session_id, "items": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"history error: {e}")


# 证明服务器启动即可
@router.get("/health")
async def health():
    """
    检查服务是否正常
    """
    return {"ok": True}

# 8. 单独启动时的应用组装（合并运行请使用 main_service）
app = FastAPI(
    title="健康医学常识-查询API",
    description="此文档是健康医学常识知识库查询流程的API接口说明"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)