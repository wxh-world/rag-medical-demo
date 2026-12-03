"""合并服务：导入 + 查询运行在同一进程。

Milvus Lite（`data/milvus.db`）同一时间只允许一个进程持有锁，
因此导入和查询不能再拆成两个 uvicorn 进程，否则会互相锁死。
本模块把两个路由合并到一个 FastAPI 应用里，共享同一个 Milvus 客户端单例。

启动：
    uvicorn web.api.main_service:app --host 0.0.0.0 --port 8000 --reload

页面：
    http://127.0.0.1:8000/           -> 问答页
    http://127.0.0.1:8000/chat.html  -> 问答页
    http://127.0.0.1:8000/import.html -> 导入页
"""

import uvicorn
from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from web.api.import_service import router as import_router
from web.api.query_service import router as query_router

app = FastAPI(
    title="健康医学常识知识库-服务",
    description="导入与问答接口合并运行，避免 Milvus Lite 的多进程锁冲突"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 两个路由的路径不重叠：/upload、/status 与 /query、/stream、/history
app.include_router(import_router)
app.include_router(query_router)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
