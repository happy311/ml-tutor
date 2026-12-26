# ML Tutor

Upload a CSV, choose what to predict, and see each step of linear regression, SVM or a decision tree.

## Run on your computer
Needs Python 3.10 or newer.

    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app.main:app --reload

Open http://localhost:8000

## Deploy (Render, as one example)
1. Push this folder to a GitHub repository.
2. On render.com choose New, then Web Service, and connect the repository.
3. Render detects the Dockerfile. Pick a plan and deploy.

Any host that runs Docker also works:

    docker build -t ml-tutor .
    docker run -p 8000:8000 ml-tutor

## Layout
- `app/main.py`: API
- `app/train.py`, `app/pipeline.py`: steps and explanations
- `app/algorithms/`: one class per card; add new ones here
- `app/jobs.py`, `app/storage.py`: queue and file storage
- `static/index.html`: the web page

## Before you scale or go public
- Jobs run in threads and live in memory, so run **one** server process. For more, move jobs to Redis + RQ.
- Uploads are saved to local disk and never deleted. Use object storage and add cleanup.
- There is no login or rate limit. Add both before sharing widely, and don't upload private data.
- "ordered" sorts low, medium, high correctly; other values are ordered alphabetically.
