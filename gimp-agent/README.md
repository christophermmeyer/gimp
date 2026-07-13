# GIMP Agent

An LLM agent that edits images from **plain-text instructions**. You give it a
prompt (e.g. *"make this 300px wide"*) and an image; the agent asks an LLM
(Anthropic Claude, OpenAI GPT, or xAI Grok) which image operation to perform, then executes
that operation by driving **GIMP** in headless batch mode.

This is the initial build, shipping with a single tool — **image resizing** —
and a structure designed to make adding more GIMP tools straightforward.

---

## Architecture / Build plan

```
             prompt + image
                   │
                   ▼
        ┌──────────────────────┐        tool schemas
        │      GimpAgent        │◀────────────────────────┐
        │  (orchestration loop) │                          │
        └──────────┬───────────┘                    ┌──────┴───────┐
                   │ messages + tools               │ ToolRegistry │
                   ▼                                 └──────┬───────┘
        ┌──────────────────────┐                           │
        │  LLM (Anthropic,     │   tool_use  ──────────────┘
        │   OpenAI, or xAI)    │   (name + params)
        │    chat/messages API │
        └──────────┬───────────┘
                   │ chosen tool + params
                   ▼
        ┌──────────────────────┐      Script-Fu      ┌──────────────┐
        │     Tool.run(...)     │────────────────────▶│  GimpRunner  │
        │  (e.g. ResizeTool)    │                     │ gimp -i -b … │
        └──────────────────────┘                     └──────┬───────┘
                                                            │
                                                     edited image file
```

### Request flow

1. **Input** — the user supplies a prompt and an image path (CLI: `gimp-agent`).
2. **Plan** — `GimpAgent` sends the prompt plus the available tool schemas to
   the configured LLM provider with tool use enabled.
3. **Decide** — The model responds with a tool call naming a tool
   (e.g. `resize_image`) and its parameters (e.g. `{"width": 300}`).
4. **Execute** — the agent looks the tool up in the `ToolRegistry`, injects the
   current image path and a fresh output path, and calls `tool.run(...)`. The
   tool builds a Script-Fu snippet and runs it through `GimpRunner`.
5. **Loop** — the tool result (or error) is fed back to the model. Steps 3–4 repeat
   so multi-step edits chain (each step operates on the previous step's output),
   until the model stops calling tools or `max_iterations` is reached.
6. **Output** — the final edited image path and a short summary are returned.

### Why GIMP batch mode (Script-Fu)?

Running `gimp -i -b '(…script-fu…)'` keeps the agent decoupled from any specific
GIMP Python-binding version and works with the stock `gimp` package on most
Linux distributions — ideal for a small, reproducible Docker image. The
`GimpRunner` is the single seam where an alternative backend (GIMP 3 Python API,
a long-lived GIMP process, etc.) could later be swapped in.

### Key components

| Module | Responsibility |
| --- | --- |
| `gimp_agent/agent.py` | LLM tool-use loop, step chaining, error handling. |
| `gimp_agent/providers/` | Provider adapters (Anthropic, OpenAI, xAI Grok). |
| `gimp_agent/tools/base.py` | `Tool` interface + `ToolResult`. |
| `gimp_agent/tools/registry.py` | Name → tool lookup, Anthropic schema export. |
| `gimp_agent/tools/resize.py` | The `resize_image` tool (Script-Fu builder). |
| `gimp_agent/gimp_runner.py` | Headless GIMP invocation + error handling. |
| `gimp_agent/config.py` | Env-driven configuration. |
| `gimp_agent/cli.py` | Command-line entry point. |

### Extending with new tools

1. Create a `Tool` subclass in `gimp_agent/tools/` with a `name`,
   `description`, `input_schema` (JSON schema for the LLM), and a `run(...)`
   method that builds and runs Script-Fu.
2. Register it in `default_registry()` in `gimp_agent/tools/__init__.py`.

That's it — the new tool is automatically advertised to the LLM. Natural next
tools: crop, rotate/flip, brightness/contrast, convert format, blur/sharpen.

---

## Requirements

- Python 3.10+
- GIMP 2.10 (provides the Script-Fu batch interpreter) — installed in the
  Docker image; install locally with `apt install gimp` (or your OS equivalent)
  if running outside Docker.
- An API key for your chosen provider:
  - Anthropic: `ANTHROPIC_API_KEY` (default provider)
  - OpenAI: `OPENAI_API_KEY` with `LLM_PROVIDER=openai`
  - xAI Grok: `XAI_API_KEY` with `LLM_PROVIDER=xai`

## Usage (Docker — recommended)

```bash
cd gimp-agent
cp .env.example .env          # then set ANTHROPIC_API_KEY
mkdir -p data/input data/output
cp /path/to/photo.png data/input/

docker compose build
docker compose run --rm agent \
  "resize this to 300 pixels wide, keep the aspect ratio" \
  --file /data/input/photo.png \
  --output-dir /data/output
```

The edited image is written to `data/output/`.

## Usage (local, without Docker)

```bash
cd gimp-agent
pip install -r requirements.txt     # or: pip install .
export ANTHROPIC_API_KEY=sk-ant-...
# or for OpenAI:
# export LLM_PROVIDER=openai
# export OPENAI_API_KEY=sk-...
# or for xAI Grok:
# export LLM_PROVIDER=xai
# export XAI_API_KEY=xai-...

gimp-agent "make it half the size" --file photo.png --output-dir outputs
# or: python -m gimp_agent "..." --file photo.png
```

## Configuration

All configuration is via environment variables (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `anthropic` | LLM backend: `anthropic`, `openai`, or `xai`. |
| `ANTHROPIC_API_KEY` | — (required for Anthropic) | Anthropic API key. |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-5` | Claude model to use. |
| `OPENAI_API_KEY` | — (required for OpenAI) | OpenAI API key. |
| `OPENAI_MODEL` | `gpt-4o` | OpenAI model to use. |
| `XAI_API_KEY` | — (required for xAI) | xAI API key for Grok models. |
| `XAI_MODEL` | `grok-4.3` | Grok model to use. |
| `GIMP_BINARY` | `gimp` | GIMP executable name/path. |
| `GIMP_TIMEOUT` | `120` | Per-invocation timeout (seconds). |
| `AGENT_MAX_ITERATIONS` | `6` | Max LLM tool-use iterations per request. |
| `AGENT_MAX_TOKENS` | `1024` | Max tokens per LLM response. |

## The resize tool

`resize_image` accepts (the LLM fills these from the prompt):

- `percentage` — scale both dimensions by a percent (`50` = half, `200` = double).
- `width` and `height` — scale to that box; with `keep_aspect_ratio` (default
  `true`) the image is fit inside the box.
- a single `width` **or** `height` — the other is derived from the aspect ratio.

## Development & tests

The test suite mocks both the LLM and GIMP, so it runs anywhere without an API
key or a GIMP install:

```bash
cd gimp-agent
pip install -r requirements-dev.txt
pytest
```

## Notes & limitations

- This initial build ships one tool (resize). The architecture is built for
  adding more.
- GIMP batch startup adds latency per request; a future optimization is to keep
  a warm GIMP process or move to the GIMP 3 Python API behind `GimpRunner`.
- Output format is inferred from the output filename extension by GIMP.
```
