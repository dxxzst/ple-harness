"""PLE harness entry point.

Starts the WebSocket server on ``$PORT`` (default 8765) and runs
``agent.solve`` for each task the evaluator sends. The model endpoint, key
and model name come from the environment; see ``model_client.py``.
"""

import agent
import taskbridge

if __name__ == "__main__":
    taskbridge.run(agent.solve)
