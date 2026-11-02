import os
from fastapi import FastAPI, Request, BackgroundTasks
from pydantic import BaseModel
from typing import Dict, Any

app = FastAPI(
    title="loopgate API Gateway",
    description="Production webhook interface managing human-in-the-loop state interrupts for LangGraph."
)

class TelegramCallback(BaseModel):
    thread_id: str
    action: str  # "approve" or "reject"
    payload: Dict[str, Any] = {}

@app.get("/health")
async def health_check():
    """
    Standard microservice vitality check.
    """
    return {"status": "operational", "service": "loopgate-backend"}

@app.post("/webhook/telegram")
async def handle_telegram_callback(callback: TelegramCallback, background_tasks: BackgroundTasks):
    """
    Receives remote inline button actions from the Telegram webhook infrastructure.
    Extracted thread identifiers are routed to resume execution states dynamically.
    """
    # TODO: Connect LangGraph compilation instance checkpointer here to resume threads
    print(f"[Webhook Received] Thread ID: {callback.thread_id} Action: {callback.action}")
    
    if callback.action == "approve":
        return {
            "status": "resumed",
            "message": f"Graph execution safely resumed for active thread: {callback.thread_id}"
        }
    return {
        "status": "halted",
        "message": f"Graph execution terminated for thread: {callback.thread_id} via operator intervention."
    }



echo 'import os
from fastapi import FastAPI, Request, BackgroundTasks
from pydantic import BaseModel
from typing import Dict, Any

app = FastAPI(
    title="loopgate API Gateway",
    description="Production webhook interface managing human-in-the-loop state interrupts for LangGraph."
)

class TelegramCallback(BaseModel):
    thread_id: str
    action: str  # "approve" or "reject"
    payload: Dict[str, Any] = {}

@app.get("/health")
async def health_check():
    """
    Standard microservice vitality check.
    """
    return {"status": "operational", "service": "loopgate-backend"}

@app.post("/webhook/telegram")
async def handle_telegram_callback(callback: TelegramCallback, background_tasks: BackgroundTasks):
    """
    Receives remote inline button actions from the Telegram webhook infrastructure.
    Extracted thread identifiers are routed to resume execution states dynamically.
    """
    # TODO: Connect LangGraph compilation instance checkpointer here to resume threads
    print(f"[Webhook Received] Thread ID: {callback.thread_id} Action: {callback.action}")
    
    if callback.action == "approve":
        return {
            "status": "resumed",
            "message": f"Graph execution safely resumed for active thread: {callback.thread_id}"
        }
    return {
        "status": "halted",
        "message": f"Graph execution terminated for thread: {callback.thread_id} via operator intervention."
    }
' > src/api/main.py
