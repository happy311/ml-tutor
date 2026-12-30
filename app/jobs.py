"""In-process queue. Replace submit/get with Redis + RQ to add separate workers."""
import uuid
from concurrent.futures import ThreadPoolExecutor

pool = ThreadPoolExecutor(max_workers=2)
jobs = {}

def submit(fn):
    jid = uuid.uuid4().hex
    while len(jobs) >= 20: jobs.pop(next(iter(jobs)))
    job = jobs[jid] = {"status": "running", "steps": []}
    def log(title, text, values=None):
        job["steps"].append({"title": title, "text": text, "values": values})
    def run():
        try:
            fn(log)
            job["status"] = "done"
        except Exception as e:
            job.update(status="failed", error=str(e))
    pool.submit(run)
    return jid
