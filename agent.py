"""Agent loop for a PLEBench harness.

For one task: explore the task container, make a short written plan, then
loop (reason -> act via tools -> observe) until the deliverables are written
or the budget ends. The agent is generic: it never hard-codes a task answer.
It reads the task, computes with code, writes each deliverable where the task
asks, and re-opens it to check it.

Budget: at most ``MAX_CALLS`` model calls and ``MAX_SECONDS`` seconds per
task, and never past the evaluator's own deadline. When the budget ends (or
the evaluator cancels), the loop stops and sends ``done`` with a summary of
what exists.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from typing import Any

import taskbridge
from model_client import ModelClient, ModelError

MAX_CALLS = 60  # model calls per task
MAX_SECONDS = 5 * 3600  # 5 hours per task, inside the evaluator's 6 hours
WRAP_UP_SEC = 240  # ask for the summary this long before the time limit
RESULT_CHARS = 20_000  # a longer tool result loses its middle
MAX_OUTPUT_TOKENS = 32000
MAX_NUDGES = 3  # empty or cut-off replies get a "continue" this many times
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# How endpoints word a 400 saying the conversation no longer fits.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)

SYSTEM = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. First write a short plan: the deliverables the task asks for, the \
checks each one must pass, and the order you will do them in. Then follow the plan. Read the task and the files \
it points to before you start. Compute with code, not by hand, and check units and code clauses against the \
source files, not from memory. Write each deliverable exactly where and in the format the task asks, then open \
it again to check it. Use the task's MCP servers (documents, spreadsheets, email, CAD) when the task points at \
them. When you are done, reply without calling a tool: a short summary of each deliverable, where it is, and \
the key results."""

PLAN_PROMPT = """Write your short plan now, as plain text, no tool calls: the deliverables the task asks for, \
the checks each one must pass, and the order you will do them in. Keep it under 20 lines."""

WRAP_UP = {
    "role": "user",
    "content": "Time is almost up. Stop and reply with your summary.",
}


def log_event(event: str, **fields: Any) -> None:
    """Writes one structured JSON log line to stdout."""
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "level": "info", "event": event, **fields}
    print(json.dumps(record), file=sys.stdout, flush=True)


def clip(text: str) -> str:
    """Truncates `text` in the middle if it exceeds `RESULT_CHARS`."""
    if len(text) <= RESULT_CHARS:
        return text
    half = RESULT_CHARS // 2
    return (
        f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
        f" ...]\n{text[-half:]}"
    )


def tool(name: str, description: str, **params: str) -> dict[str, Any]:
    """Builds an OpenAI function-tool definition dictionary."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    tool(
        "mcp_list_tools",
        "List the tools of the task's MCP servers (documents, spreadsheets,"
        " email, CAD). Returns nothing when the task has no MCP servers.",
    ),
    tool(
        "mcp_call_tool",
        "Call one tool on one of the task's MCP servers.",
        server="string",
        tool="string",
        arguments="string",
    ),
]


class MCPTools:
    """Lazy MCP clients for the task's MCP servers, via taskbridge."""

    def __init__(self, session: taskbridge.Session):
        self.session = session
        self._clients: dict[str, taskbridge.MCPClient] = {}
        self._listed: str | None = None

    async def _client(self, name: str) -> taskbridge.MCPClient:
        if name not in self._clients:
            server = next(
                (s for s in self.session.mcp_servers if s.get("name") == name),
                None,
            )
            if server is None:
                raise taskbridge.TaskError(f"no MCP server named {name}")
            client = taskbridge.MCPClient(self.session, str(server.get("url") or ""))
            await client.initialize()
            self._clients[name] = client
        return self._clients[name]

    async def list_tools(self) -> str:
        """Returns a compact summary of every MCP server's tools."""
        if self._listed is not None:
            return self._listed
        if not self.session.mcp_servers:
            self._listed = "This task has no MCP servers."
            return self._listed
        parts = []
        for server in self.session.mcp_servers:
            name = str(server.get("name") or "")
            try:
                tools = await (await self._client(name)).list_tools()
            except (taskbridge.TaskError, taskbridge.MCPError) as exc:
                parts.append(f"{name}: error listing tools: {exc}")
                continue
            lines = [
                f"- {t.get('name')}: {(t.get('description') or '')[:200]}"
                for t in tools
            ]
            parts.append(f"Server {name} ({len(tools)} tools):\n" + "\n".join(lines))
        self._listed = clip("\n\n".join(parts))
        return self._listed

    async def call_tool(self, server: str, name: str, arguments: str) -> str:
        """Calls one MCP tool and returns its content as text."""
        try:
            args = json.loads(arguments or "{}")
            if not isinstance(args, dict):
                raise TypeError("not a JSON object")
        except (TypeError, ValueError) as exc:
            return f"error: the arguments are not a JSON object ({exc})"
        try:
            result = await (await self._client(server)).call_tool(name, args)
        except (taskbridge.TaskError, taskbridge.MCPError) as exc:
            return f"error: {type(exc).__name__}: {exc}"
        texts = []
        for block in result.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                texts.append(str(block.get("text") or ""))
        if not texts:
            return clip(json.dumps(result)[:RESULT_CHARS])
        return clip("\n".join(texts))


async def run_tool(
    session: taskbridge.Session,
    mcp: MCPTools,
    fn: dict[str, Any],
    written: list[str],
) -> str:
    """Executes one model tool call in the task container."""
    name = fn["name"]
    try:
        args = json.loads(fn["arguments"] or "{}")
        if not isinstance(args, dict):
            raise TypeError("not a JSON object")
        fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
        fn["arguments"] = "{}"
        return (
            f"error: the arguments are not a JSON object ({exc}); send the"
            " call again"
        )
    try:
        if name == "bash":
            result = await session.exec(args["command"])
            return clip(f"exit code {result['exit_code']}\n{result['output']}")
        if name == "read_file":
            return clip(
                (await session.read_file(args["path"])).decode("utf-8", "replace")
            )
        if name == "write_file":
            size = await session.write_file(args["path"], args["content"])
            written.append(str(args["path"]))
            return f"wrote {size} bytes to {args['path']}"
        if name == "mcp_list_tools":
            return await mcp.list_tools()
        if name == "mcp_call_tool":
            return await mcp.call_tool(
                args["server"], args["tool"], args.get("arguments") or "{}"
            )
        return f"error: there is no tool named {name}"
    except (taskbridge.TaskError, KeyError, ValueError) as exc:
        return f"error: {type(exc).__name__}: {exc}"


async def shorten(session: taskbridge.Session, messages: list[dict[str, Any]]) -> bool:
    """Truncates the older half of long tool results to save context."""
    long = [
        n
        for n, m in enumerate(messages)
        if m["role"] == "tool" and len(str(m["content"])) > 2 * CUT_KEEP
    ]
    if not long:
        return False
    for n in long[: max(1, len(long) // 2)]:
        messages[n]["content"] = (
            str(messages[n]["content"])[:CUT_KEEP]
            + "\n[... cut to save context; run the tool again if needed]"
        )
    await session.log(f"context full: cut {len(long)} old tool results")
    return True


def assistant_message(reply: dict[str, Any]) -> dict[str, Any]:
    """Rebuilds the assistant turn from a model reply, keeping tool calls."""
    message: dict[str, Any] = {"role": "assistant"}
    if reply["content"]:
        message["content"] = reply["content"]
    if reply["tool_calls"]:
        message["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": call["arguments"],
                },
            }
            for call in reply["tool_calls"]
        ]
    return message


async def _solve(session: taskbridge.Session) -> str:
    """The agent loop. Returns the final summary for `done`."""
    started = time.monotonic()
    deadline = started + MAX_SECONDS
    written: list[str] = []
    calls = 0
    client = ModelClient()
    mcp_tools = MCPTools(session)
    log_event("task_start", workdir=session.workdir,
              time_left_sec=session.time_left(),
              instruction=session.instruction[:500])

    # 1. Explore: show the model the task container's layout.
    listing = ""
    try:
        result = await session.exec("ls -la; echo ---; find . -maxdepth 2 -type f | head -60")
        listing = result["output"][:8000]
    except (taskbridge.TaskError, taskbridge.Cancelled) as exc:
        listing = f"(could not list files: {exc})"
    log_event("explore", listing_chars=len(listing))

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM.format(workdir=session.workdir)},
        {
            "role": "user",
            "content": session.instruction
            + "\n\nFiles in the task container:\n" + listing,
        },
    ]

    def time_left() -> float | None:
        """Seconds left before the earlier of the two deadlines."""
        left = deadline - time.monotonic()
        task_left = session.time_left()
        if task_left is not None:
            left = min(left, task_left)
        return max(left, 0.0)

    # 2. Plan: one call, no tools, asking for a short written plan.
    try:
        reply = await client.chat(
            messages + [{"role": "user", "content": PLAN_PROMPT}],
            tool_choice="none",
            max_output_tokens=4096,
        )
        calls += 1
        if reply["content"]:
            messages.append({"role": "assistant", "content": reply["content"]})
            session.final_message = reply["content"]
            log_event("plan", chars=len(reply["content"]))
    except (ModelError, taskbridge.Cancelled) as exc:
        log_event("plan_failed", error=str(exc)[:200])

    # 3. Loop: reason -> act -> observe, inside the budget.
    nudges, head = 0, ""
    try:
        while True:
            if session.cancelled.is_set():
                raise taskbridge.Cancelled()
            left = time_left()
            if calls >= MAX_CALLS:
                log_event("budget_calls", calls=calls)
                break
            if left < WRAP_UP_SEC:
                break
            wrap_up = left < 2 * WRAP_UP_SEC
            if wrap_up and messages[-1:] != [WRAP_UP]:
                messages.append(dict(WRAP_UP))
            try:
                reply = await asyncio.wait_for(
                    client.chat(
                        messages,
                        tools=TOOLS,
                        tool_choice="none" if wrap_up else "auto",
                        max_output_tokens=MAX_OUTPUT_TOKENS,
                    ),
                    timeout=None if wrap_up else max(left - WRAP_UP_SEC, 1),
                )
            except asyncio.TimeoutError:
                continue
            except ModelError as exc:
                if CONTEXT_FULL.search(str(exc)) and await shorten(session, messages):
                    continue
                # A model failure is not a reason to lose the task: stop the
                # loop and still try to summarize what exists.
                log_event("model_error", error=str(exc)[:300])
                break
            calls += 1
            if reply["usage"]["input_tokens"] or reply["usage"]["output_tokens"]:
                await session.usage(
                    client.model,
                    reply["usage"]["input_tokens"],
                    reply["usage"]["output_tokens"],
                    reply["usage"]["cache_read_tokens"],
                )
            text = head + (reply["content"] or "")
            if text:
                session.final_message = text
            log_event("call", n=calls, tools=len(reply["tool_calls"]),
                      finish=reply["finish_reason"],
                      in_tokens=reply["usage"]["input_tokens"],
                      out_tokens=reply["usage"]["output_tokens"])
            if wrap_up or not reply["tool_calls"]:
                if wrap_up or (reply["content"] and reply["finish_reason"] != "length") \
                        or nudges == MAX_NUDGES:
                    return session.final_message
                nudges, head = nudges + 1, text
                messages.append(assistant_message(reply))
                messages.append({
                    "role": "user",
                    "content": (
                        "Your reply was cut off; continue where it stopped."
                        if reply["finish_reason"] == "length"
                        else "Continue the task, and finish with your summary."
                    ),
                })
                continue
            nudges, head = 0, ""
            messages.append(assistant_message(reply))
            for call in reply["tool_calls"]:
                await session.log(
                    f"{call['name']} {call['arguments'][:200]}"
                )
                content = await run_tool(session, mcp_tools, call, written)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": content,
                })
            left = time_left()
            messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"

        # 4. Budget spent: one last no-tool call for the summary, then stop.
        try:
            reply = await client.chat(
                messages + [{"role": "user", "content": WRAP_UP["content"]}],
                tool_choice="none",
                max_output_tokens=8192,
            )
            if reply["content"]:
                session.final_message = reply["content"]
        except (ModelError, taskbridge.Cancelled) as exc:
            log_event("final_summary_failed", error=str(exc)[:200])
        if written:
            session.final_message += (
                "\n\nFiles written: " + ", ".join(written)
            )
        log_event("task_done", calls=calls, files_written=len(written))
    finally:
        await client.close()

    return session.final_message or "(stopped: no summary produced)"


async def solve(session: taskbridge.Session) -> str:
    """Entry point for taskbridge.run. Never lets a cancel lose the summary."""
    try:
        return await _solve(session)
    except (taskbridge.Cancelled, asyncio.CancelledError):
        summary = session.final_message or "(stopped: time is up)"
        log_event("cancelled", summary_chars=len(summary))
        return summary
