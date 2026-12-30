import io
import pandas as pd
from fastapi import FastAPI, HTTPException, Request as Http, Response, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import agent, auth, jobs, pipeline, storage, train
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

@app.get("/api/algorithms")
def algorithms():
    return [{"id": k, "name": a.name, "about": a.about} for k, a in REGISTRY.items()]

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
def start(req: Request):
    if req.algorithm not in REGISTRY: raise HTTPException(404, "Unknown algorithm.")
    return {"job_id": jobs.submit(lambda log: train.run(req, log))}

@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    if job_id not in jobs.jobs: raise HTTPException(404, "Job not found.")
    return jobs.jobs[job_id]

app.mount("/", StaticFiles(directory="static", html=True))
