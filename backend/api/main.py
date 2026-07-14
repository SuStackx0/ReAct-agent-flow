from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from backend.services.runner import run_graph

app = FastAPI(title="Multi-Agent System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # fine for local dev
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()   # complete the WebSocket handshake
    try:
        while True:
            # wait for user to send a message
            data = await websocket.receive_json()
            user_input = data.get("message", "").strip()

            if not user_input:
                continue

            # stream agent events back as they happen
            async for event in run_graph(user_input):
                await websocket.send_json(event.model_dump())

    except WebSocketDisconnect:
        pass  # client closed the tab — clean exit, nothing to do
