# ML Tutor

Upload a CSV, choose what to predict, and see each step of linear regression, SVM or a decision tree.

## Run on your computer
Needs Python 3.10 or newer.

    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app.main:app --reload

Open http://localhost:8000

## Turn on the tutor chat
Get an API key from the Claude Console, then set it before starting the server (API use is billed):

    export ANTHROPIC_API_KEY=your-key        # Windows Command Prompt: set ANTHROPIC_API_KEY=your-key

On a host, add it as an environment variable. Never put it in the code. Set `TUTOR_MODEL` to change the model.

If `ANTHROPIC_API_KEY` is missing or the call fails, the tutor uses `OPENAI_API_KEY` instead (model: `OPENAI_MODEL`, default `gpt-6-luna`).

## Sign in
Choose Create account on the first visit. Accounts are kept in `users.db`. Sessions end when the server restarts.
Serve it over HTTPS when deployed, and set the session cookie to secure. Many hosts erase local files on redeploy, which removes accounts.

## Tasks
Each finished run is saved per account in `users.db` (results, graphs and a few sample values, not the whole dataset). Delete a task from the Tasks page. PDF uses the browser print window.

## Image CNN
The CNN needs PyTorch, installed by requirements.txt. On Linux without a GPU, install the much smaller CPU build first:

    pip install torch --index-url https://download.pytorch.org/whl/cpu

Training runs on the CPU and can take several minutes for many images. The host needs enough memory and disk for PyTorch.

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
- Datasets are not saved by the app: the CSV stays in the browser and is sent with each request. Results of the last 20 runs stay in memory until restart.
- There is no rate limit or password reset. Add them before sharing widely, and don't upload private data.
- "ordered" sorts low, medium, high correctly; other values are ordered alphabetically.
