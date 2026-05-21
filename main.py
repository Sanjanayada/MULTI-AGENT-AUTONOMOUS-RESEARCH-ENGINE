import uuid
from dotenv import load_dotenv
load_dotenv() # <--- THIS MUST BE AT THE TOP

from fastapi import FastAPI, WebSocket, BackgroundTasks
from engine.graph import research_graph

app = FastAPI(title="Multi-Agent Research Engine")
tasks = {}

async def run_research(task_id: str, query: str, websocket: WebSocket = None):
    initial_state = {
        "query": query, 
        "iterations": 0, 
        "confidence_score": 0,
        "context": [],
        "report": "",
        "critique": "",
        "status": "Starting..."
    }
    
    async for event in research_graph.astream(initial_state):
        for node, values in event.items():
            status_msg = values.get("status", f"Processing {node}...")
            tasks[task_id] = status_msg
            if websocket:
                await websocket.send_json({"task_id": task_id, "step": node, "status": status_msg})
    
    if websocket:
        final_state = await research_graph.ainvoke(initial_state)
        await websocket.send_json({
            "status": "Finished", 
            "report": final_state.get('report', "No report generated.")
        })

@app.get("/")
def read_root():
    return {"status": "Research Engine API is running"}

@app.post("/research")
def start_research(query: str, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    tasks[task_id] = "Queued"
    background_tasks.add_task(run_research, task_id, query)
    return {"task_id": task_id}

@app.websocket("/ws/{task_id}")
async def websocket_endpoint(websocket: WebSocket, task_id: str):
    await websocket.accept()
    query = await websocket.receive_text()
    await run_research(task_id, query, websocket)