# AI Physicist: tool layer prototype

Supporting code for the design document *Checking NASA Orbits with an AI Physicist* (DATA 305 final project).

The project stops at the design phase, so there is no LLM agent here. This code implements the part of the design that does all the computing: the four tools, with Pydantic-validated inputs and outputs. The notebook then replays the design's sample run step by step, with the agent's Thoughts scripted.

## Files

| File | What it is |
| --- | --- |
| `ai_physicist.py` | The four tools (`lookup_body`, `fetch_vectors`, `compute_kinematics`, `make_plot`), `run_tool()` which returns errors as Observations, and a small reflection-memory store |
| `ai_physicist_demo.ipynb` | Scripted walkthrough of "Do the planets really obey Kepler's 3rd law?" using live Horizons data |

## Running it

1. `pip install numpy matplotlib pydantic requests`
2. Put both files in the same folder and run the notebook top to bottom.

You need internet access. NASA JPL Horizons is free and needs no API key, and no LLM key is used.

## What the demo shows

- Real tool calls against NASA JPL Horizons, with every number computed in code.
- Guardrails firing:
  - an unknown body is refused instead of guessed;
  - a bad step size (`"1 month"`) fails validation and is retried;
  - a time span shorter than one orbit is refused.
- A plot of log T against log a, compared with Kepler's slope of 1.5.
- A report built only from tool outputs, and a reflection note saved for next time.
