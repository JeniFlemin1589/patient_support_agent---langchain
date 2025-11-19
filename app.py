# # app.py
# import os
# import asyncio
# from datetime import datetime
# from fastapi import FastAPI, HTTPException, Request
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel

# # import your agent functions
# try:
#     from agent import init_db, handle_user_query_agentic
# except Exception as e:
#     raise ImportError("Could not import agent.py. Make sure agent.py is in the same folder.") from e

# app = FastAPI(title="Patient Support Chat API (chat-only)")

# # Read allowed front-end origins from env (comma separated)
# _frontend_origins = os.getenv("FRONTEND_ORIGINS", "http://localhost:3000")
# allow_origins = [o.strip() for o in _frontend_origins.split(",") if o.strip()]

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=allow_origins,
#     allow_credentials=True,
#     allow_methods=["POST", "OPTIONS"],
#     allow_headers=["*"],
# )

# class ChatRequest(BaseModel):
#     email: str
#     message: str

# class ChatResponse(BaseModel):
#     agent: str
#     reply: str
#     timestamp: str

# @app.on_event("startup")
# def on_startup():
#     # initialise DB and other singletons
#     init_db()
#     print("Startup complete. Allowed CORS origins:", allow_origins)

# @app.post("/chat", response_model=ChatResponse)
# async def chat_endpoint(req: ChatRequest, request: Request):
#     # validate
#     if not req.email or not req.message:
#         raise HTTPException(status_code=400, detail="email and message required")

#     # run the blocking agent call in a threadpool
#     loop = asyncio.get_running_loop()
#     try:
#         agent_used, reply = await loop.run_in_executor(None, handle_user_query_agentic, req.email, req.message)
#     except Exception as e:
#         # return 500 on error
#         raise HTTPException(status_code=500, detail=f"Agent error: {e}")

#     ts = datetime.utcnow().isoformat() + "Z"
#     return {"agent": agent_used, "reply": reply, "timestamp": ts}
# app.py




import os
import asyncio
from datetime import datetime
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# import your agent functions
try:
    from agent import init_db, handle_user_query_agentic
except Exception as e:
    raise ImportError("Could not import agent.py. Make sure agent.py is in the same folder.") from e

app = FastAPI(title="Patient Support Chat API (chat-only)")

# Read allowed front-end origins from env (comma separated)
_frontend_origins = os.getenv("FRONTEND_ORIGINS", "http://localhost:3000")
allow_origins = [o.strip() for o in _frontend_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    email: str
    message: str

class ChatResponse(BaseModel):
    agent: str
    reply: str
    timestamp: str

@app.on_event("startup")
def on_startup():
    # initialise DB and other singletons
    init_db()
    print("Startup complete. Allowed CORS origins:", allow_origins)

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest, request: Request):
    # validate
    if not req.email or not req.message:
        raise HTTPException(status_code=400, detail="email and message required")

    # run the blocking agent call in a threadpool
    loop = asyncio.get_running_loop()
    try:
        agent_used, reply = await loop.run_in_executor(None, handle_user_query_agentic, req.email, req.message)
    except Exception as e:
        # return 500 on error
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")

    ts = datetime.utcnow().isoformat() + "Z"
    return {"agent": agent_used, "reply": reply, "timestamp": ts}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)), reload=True)
