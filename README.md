# ple-harness

An agent harness for the Kaggle competition "Google - Agent Harness on
Physical-Engineering's Last Exam". It is a WebSocket server that drives a
model through real engineering tasks (structural, civil, electrical,
mechanical). For each task it explores the task container, writes a short
plan, then works in a reason-act-observe loop until the deliverables are
written and checked, or the budget ends.

## How the pieces fit

- `serve.py` — entry point. Starts the WebSocket server on `$PORT` and runs
  `agent.solve` for each task.
- `taskbridge.py` — the serve protocol (copied from the competition kit's
  minimal sample, Apache-2.0). One `Session` per task: `exec`, `read_file`,
  `write_file`, `http` to the task's MCP servers, plus `log` and `usage`
  reports and the `done` / `error` finish messages.
- `agent.py` — the agent loop. Explore, plan, then loop with a budget of 60
  model calls and 5 hours per task. Tools: `bash`, `read_file`, `write_file`,
  `mcp_list_tools`, `mcp_call_tool`. On cancel or budget end it writes what
  exists and sends `done` with a summary. Logs structured JSON lines to
  stdout.
- `model_client.py` — OpenAI-compatible chat completions over HTTP. Reads
  the base URL, key and model name only from the environment
  (`MODEL_BASE_URL` / `OPENAI_BASE_URL`, `MODEL_API_KEY`, `MODEL_NAME`).
  Supports tool calls and plain text replies. Retries once on a transient
  network error.
- `submission.yaml` — the entry: name, `model_api`
  (`google-cloud/gemini-3.8-flash`), install and serve commands, and the
  non-secret `LOG_LEVEL` setting.
- `requirements.txt` — `websockets` and `httpx` only. Python 3.12.

## Run it locally

Once a model key exists, run the server with the key in the environment
(never in a file in this repository):

```sh
export MODEL_BASE_URL="https://<your-model-endpoint>/v1"
export MODEL_API_KEY="<your key>"
export MODEL_NAME="<model id>"
export PORT=8765
python serve.py
```

The server binds `0.0.0.0:$PORT` and waits for the evaluator to connect and
send a task. The competition's own checks (`kit check`, `eval/run.py`) are
the way to run it against the dev tasks; see the kit repository for those.

## Notes

- No API key, token or password lives in this repository. The model key
  comes from the environment only.
- The harness is generic: it never hard-codes a task answer. It reads each
  task, computes with code, writes deliverables where the task asks, and
  re-opens them to check.
