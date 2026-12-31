import io, json
import pandas as pd
from fastapi import FastAPI, HTTPException, Request as Http, Response, UploadFile, Form
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import agent, auth, images, jobs, pipeline, storage, train
from .algorithms import REGISTRY
from . import more  # registers the extra cards

app = FastAPI()
LIMIT = 5 * 1024 * 1024

class Request(BaseModel):
    csv: str
    algorithm: str
    target: str
    features: list[str]
    types: dict[str, str]
    threshold: float = 0.1
    params: dict[str, float] = {}

class Question(BaseModel):
    history: list[dict[str, str]]
    csv: str | None = None
    job_id: str | None = None

@app.post("/api/ask")
def ask(q: Question):
    if not q.history or q.history[0].get("role") != "user": raise HTTPException(400, "Ask a question first.")
    return {"answer": agent.ask(q.history, q.csv, q.job_id)}

PUBLIC = {"/login.html", "/style.css", "/api/login", "/api/register"}

@app.middleware("http")
async def require_login(request: Http, call_next):
    path = request.url.path
    if path not in PUBLIC and request.cookies.get("session") not in auth.sessions:
        if path.startswith("/api/"): return JSONResponse({"detail": "Please sign in again."}, 401)
        return RedirectResponse("/login.html")
    return await call_next(request)

class Account(BaseModel):
    email: str
    password: str

def sign_in(email, response):
    response.set_cookie("session", auth.start_session(email), httponly=True, samesite="lax", max_age=86400)
    return {"ok": True}

@app.post("/api/register")
def register(a: Account, response: Response):
    email = a.email.strip().lower()
    if "@" not in email or len(a.password) < 8: raise HTTPException(400, "Use a valid email and at least 8 characters.")
    if not auth.register(email, a.password): raise HTTPException(409, "That email already has an account.")
    return sign_in(email, response)

@app.post("/api/login")
def login(a: Account, response: Response):
    email = a.email.strip().lower()
    if not auth.check(email, a.password): raise HTTPException(401, "Wrong email or password.")
    return sign_in(email, response)

@app.post("/api/logout")
def logout(request: Http, response: Response):
    auth.sessions.pop(request.cookies.get("session"), None)
    response.delete_cookie("session")
    return {"ok": True}

@app.post("/api/chat")
def chat(q: Question):
    if not q.history: raise HTTPException(400, "Ask a question first.")
    return {"answer": agent.ask(q.history, None, None, general=True)}

@app.get("/api/algorithms")
def algorithms():
    return [{"id": k, "name": a.name, "about": a.about, "inputs": a.inputs} for k, a in REGISTRY.items()]

@app.post("/api/upload")
def upload(file: UploadFile):
    data = file.file.read(LIMIT + 1)
    if len(data) > LIMIT: raise HTTPException(413, "File is larger than 5 MB.")
    try:
        df = pd.read_csv(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "Could not read this file as CSV.")
    return {"rows": len(df), "preview": df.head(8).fillna("").astype(str).values.tolist(),
            "columns": [{"name": c, "type": pipeline.guess_type(df[c]),
                         "sample": ", ".join(map(str, df[c].dropna().unique()[:3]))} for c in df]}

@app.post("/api/train")
def start(req: Request, http: Http):
    if req.algorithm not in REGISTRY: raise HTTPException(404, "Unknown algorithm.")
    email = auth.sessions[http.cookies["session"]]
    def run(log):
        steps = []
        def record(title, text, values=None):
            steps.append({"title": title, "text": text, "values": values})
            log(title, text, values)
        model = train.run(req, record)
        auth.query("insert into tasks(email,title,steps) values(?,?,?)",
                   (email, f"{REGISTRY[req.algorithm].name}: {req.target}", json.dumps(steps, default=str)))
        return model
    return {"job_id": jobs.submit(run)}

@app.post("/api/images")
def train_images(http: Http, file: UploadFile, mode: str = Form("pad"), kind: str = Form("cnn")):
    data = file.file.read(30 * 1024 * 1024 + 1)
    if len(data) > 30 * 1024 * 1024: raise HTTPException(413, "ZIP is larger than 30 MB.")
    email = owner(http)
    def run(log):
        steps = []
        def record(title, text, values=None):
            steps.append({"title": title, "text": text, "values": values})
            log(title, text, values)
        model = images.train(data, mode, record, kind)
        auth.query("insert into tasks(email,title,steps) values(?,?,?)", (email, "Image classification", json.dumps(steps)))
        return model
    return {"job_id": jobs.submit(run)}

def saved_model(job_id):
    if job_id not in jobs.models: raise HTTPException(404, "Model not available. Train again.")
    return jobs.models[job_id]

class Values(BaseModel):
    values: dict[str, str]

@app.get("/api/model/{job_id}")
def fields(job_id: str):
    return {"fields": saved_model(job_id)["fields"]}

@app.post("/api/predict/{job_id}")
def predict_row(job_id: str, body: Values):
    try:
        return saved_model(job_id)["run"](body.values)
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.post("/api/predict_image/{job_id}")
def predict_one(job_id: str, file: UploadFile):
    run = saved_model(job_id)["run"]
    try:
        return run(file.file.read(10 * 1024 * 1024))
    except Exception:
        raise HTTPException(400, "Could not read that image.")

def owner(http):
    return auth.sessions[http.cookies["session"]]

@app.get("/api/tasks")
def tasks(http: Http):
    rows = auth.query("select id,title,created,steps from tasks where email=? order by id desc", (owner(http),))
    result = []
    for i, title, created, steps in rows:
        summary = [s["text"] for s in json.loads(steps) if s["title"] in ("Test result", "Data loaded", "Task chosen")]
        result.append({"id": i, "title": title, "created": created, "summary": " ".join(summary)})
    return result

@app.get("/api/tasks/{task_id}")
def task(task_id: int, http: Http):
    rows = auth.query("select title,created,steps from tasks where id=? and email=?", (task_id, owner(http)))
    if not rows: raise HTTPException(404, "Task not found.")
    return {"title": rows[0][0], "created": rows[0][1], "steps": json.loads(rows[0][2])}

@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: int, http: Http):
    auth.query("delete from tasks where id=? and email=?", (task_id, owner(http)))
    return {"ok": True}

@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    if job_id not in jobs.jobs: raise HTTPException(404, "Job not found.")
    return jobs.jobs[job_id]

app.mount("/", StaticFiles(directory="static", html=True))
