"""
AI Physicist tool layers FOR DESIGN ONLY

four tools with Pydantic-validated input and output:
1. lookup_body
    body name           
    -> Horizons ID
2. fetch_vectors
    ID, dates, step
    -> position/velocity table (from NASA JPL Horizons)
3. compute_kinematics
    vectors, quantity
    -> measured vs predicted, percent difference
4. make_plot
    data series, labels
    -> saved figure path

also run_tool(), which turns any failure into an Observation instead of a completed crash,
and a tiny reflection-memory store.

no LLM is actually called here!!!!
in the full implementation, the ReAct agent would choose which tool to call and with what arguments;
this is just the part that does every calculation (not the choices/thinking)
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import requests
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

# CONSTANTS

HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
GM_SUN = 1.32712440018e11 
AU_KM = 149_597_870.7     
DAY_S = 86_400.0         
YEAR_D = 365.25          

# Horizons IDs for the planet bodies themselves (x99), NOT THE system barycenters (single digits)
## honestly this might have been what i spent most time on because of mars getting constantly mixed up
BODY_IDS = {
    "mercury": 199, "venus": 299, "earth": 399, "mars": 499,
    "jupiter": 599, "saturn": 699, "uranus": 799, "neptune": 899,
}
VALID_IDS = set(BODY_IDS.values())


# TOOL 2: lookup_body

class LookupBodyInput(BaseModel):
    name: str = Field(min_length=1, description="Planet name, e.g. 'Mars'")


class LookupBodyOutput(BaseModel):
    name: str
    horizons_id: int
    body_type: Literal["planet"] = "planet"


def lookup_body(args: LookupBodyInput) -> LookupBodyOutput:
    key = args.name.strip().lower()
    if key not in BODY_IDS:
        raise ValueError(
            f"Unknown body '{args.name}'. Known bodies: {', '.join(n.title() for n in BODY_IDS)}."
        )
    return LookupBodyOutput(name=key.title(), horizons_id=BODY_IDS[key])


# TOOL 2: fetch_vectors

class FetchVectorsInput(BaseModel):
    body_id: int
    center: str = "500@10"  # sun center
    start: date
    stop: date
    step: str = Field(description="Horizons step size such as '1d' or '10d'")

    @field_validator("body_id")
    @classmethod
    def id_from_lookup(cls, v: int) -> int:
        if v not in VALID_IDS: # so LLM cannot invent ID from memory
            raise ValueError(f"body_id {v} did not come from lookup_body; call lookup_body first.")
        return v

    @field_validator("step")
    @classmethod
    def step_format(cls, v: str) -> str:
        if not re.fullmatch(r"\d+[dhm]", v.strip()):
            raise ValueError(f"step '{v}' is not valid; use a number plus d, h or m, e.g. '1d' or '30d'.")
        return v.strip()

    @model_validator(mode="after")
    def start_before_stop(self):
        if self.start >= self.stop:
            raise ValueError("start must be before stop.")
        return self


class FetchVectorsOutput(BaseModel):
    body_id: int
    center: str
    jd: list[float]                      
    pos_km: list[tuple[float, float, float]]
    vel_km_s: list[tuple[float, float, float]]

    @model_validator(mode="after")
    def sane_table(self):
        n = len(self.jd)
        if n < 3:
            raise ValueError(f"Horizons returned only {n} rows; widen the dates or shrink the step.")
        if len(self.pos_km) != n or len(self.vel_km_s) != n:
            raise ValueError("Row counts for time, position and velocity do not match.")
        return self


def _parse_horizons(text: str) -> tuple[list, list, list]:
    """Read the numbers between the $$SOE and $$EOE markers (CSV vector table)."""
    if "$$SOE" not in text or "$$EOE" not in text:
        raise ValueError("No data block in the Horizons reply. Horizons said: " + text.strip()[-300:])
    block = text.split("$$SOE", 1)[1].split("$$EOE", 1)[0]
    jd, pos, vel = [], [], []
    for line in block.strip().splitlines():
        f = [c.strip() for c in line.split(",")]
        jd.append(float(f[0]))
        pos.append((float(f[2]), float(f[3]), float(f[4])))
        vel.append((float(f[5]), float(f[6]), float(f[7])))
    return jd, pos, vel


def fetch_vectors(args: FetchVectorsInput) -> FetchVectorsOutput:
    params = {
        "format": "json",
        "COMMAND": f"'{args.body_id}'",
        "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": f"'{args.center}'",
        "START_TIME": f"'{args.start.isoformat()}'",
        "STOP_TIME": f"'{args.stop.isoformat()}'",
        "STEP_SIZE": f"'{args.step}'",
        "VEC_TABLE": "'2'",        # position + velocity
        "OUT_UNITS": "'KM-S'",
        "REF_PLANE": "'ECLIPTIC'",
        "CSV_FORMAT": "'YES'",
    }
    r = requests.get(HORIZONS_URL, params=params, timeout=60)
    r.raise_for_status()
    reply = r.json()
    if "error" in reply:
        raise ValueError("Horizons error: " + reply["error"])
    jd, pos, vel = _parse_horizons(reply["result"])
    return FetchVectorsOutput(body_id=args.body_id, center=args.center, jd=jd, pos_km=pos, vel_km_s=vel)


# TOOL 3: compute_kinematics

class ComputeInput(BaseModel):
    vectors: FetchVectorsOutput
    quantity: Literal["kepler3", "acceleration"]


class ComputeOutput(BaseModel):
    quantity: str
    measured: dict[str, float]
    predicted: dict[str, float]
    percent_difference: float
    note: str


def _orbit_period_days(jd: np.ndarray, pos: np.ndarray) -> float:
    """Time for the body to sweep 360 degrees around the Sun (needs >= 1 orbit of data)."""
    angle = np.unwrap(np.arctan2(pos[:, 1], pos[:, 0]))
    swept = np.abs(angle - angle[0])
    if swept[-1] < 2 * np.pi:
        raise ValueError(
            f"The data covers only {swept[-1] / (2 * np.pi):.0%} of one orbit, so no period can be "
            "measured. Fetch a longer time span."
        )
    return float(np.interp(2 * np.pi, swept, jd) - jd[0])


def compute_kinematics(args: ComputeInput) -> ComputeOutput:
    v = args.vectors
    jd = np.array(v.jd)
    pos = np.array(v.pos_km)
    vel = np.array(v.vel_km_s)
    r = np.linalg.norm(pos, axis=1)

    if args.quantity == "kepler3":
        T_days = _orbit_period_days(jd, pos)
        one_orbit = jd <= jd[0] + T_days
        a_km = (r[one_orbit].max() + r[one_orbit].min()) / 2   
        T_yr, a_au = T_days / YEAR_D, a_km / AU_KM
        T_pred_days = 2 * np.pi * np.sqrt(a_km**3 / GM_SUN) / DAY_S  
        return ComputeOutput(
            quantity="kepler3",
            measured={"period_yr": T_yr, "semi_major_axis_au": a_au, "T2_over_a3": T_yr**2 / a_au**3},
            predicted={"period_yr": T_pred_days / YEAR_D, "T2_over_a3": 1.0},
            percent_difference=100 * (T_days - T_pred_days) / T_pred_days,
            note="Period measured from the angle swept; a = (r_max + r_min) / 2 over one orbit.",
        )

    
    dt = np.diff(jd) * DAY_S
    acc = (vel[2:] - vel[:-2]) / (dt[1:] + dt[:-1])[:, None]    
    a_meas = np.linalg.norm(acc, axis=1)
    a_pred = GM_SUN / r[1:-1] ** 2
    return ComputeOutput(
        quantity="acceleration",
        measured={"mean_acc_m_s2": float(a_meas.mean() * 1000)},
        predicted={"mean_acc_m_s2": float(a_pred.mean() * 1000)},
        percent_difference=float(100 * np.mean((a_meas - a_pred) / a_pred)),
        note="Acceleration from central differences of the velocity; prediction is GM_sun / r^2.",
    )


# TOOL 4: make_plot

class MakePlotInput(BaseModel):
    x: list[float]
    y: list[float]
    labels: list[str]
    plot_type: Literal["kepler_loglog"] = "kepler_loglog"
    title: str = "Kepler's 3rd law"
    path: str = "kepler_plot.png"

    @model_validator(mode="after")
    def same_length(self):
        if not (len(self.x) == len(self.y) == len(self.labels)) or len(self.x) == 0:
            raise ValueError("x, y and labels must be non-empty and the same length.")
        return self


class MakePlotOutput(BaseModel):
    path: str
    fitted_slope: float


def make_plot(args: MakePlotInput) -> MakePlotOutput:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lx, ly = np.log10(args.x), np.log10(args.y)
    slope, intercept = np.polyfit(lx, ly, 1) if len(lx) > 1 else (np.nan, np.nan)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    grid = np.linspace(lx.min() - 0.1, lx.max() + 0.1, 50)
    ax.plot(grid, 1.5 * grid, "--", color="gray", label="Kepler: slope 1.5")
    ax.scatter(lx, ly, zorder=3, label=f"Horizons data (fit slope {slope:.3f})")
    for xi, yi, name in zip(lx, ly, args.labels):
        ax.annotate(name, (xi, yi), textcoords="offset points", xytext=(6, -10))
    ax.set_xlabel("log10 semi-major axis a (AU)")
    ax.set_ylabel("log10 period T (years)")
    ax.set_title(args.title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.path, dpi=150)
    plt.close(fig)
    return MakePlotOutput(path=args.path, fitted_slope=float(slope))


# EXTRA TOOL: run_tool turns errors become Observations

TOOLS = {
    "lookup_body": (LookupBodyInput, lookup_body),
    "fetch_vectors": (FetchVectorsInput, fetch_vectors),
    "compute_kinematics": (ComputeInput, compute_kinematics),
    "make_plot": (MakePlotInput, make_plot),
}


def run_tool(name: str, /, **kwargs) -> dict:
    """Validate the arguments, run the tool, and return an Observation.

    Nothing raises: a bad argument or a failed call comes back as
    {"ok": False, "error": ...} so the agent can read it and retry.
    """
    if name not in TOOLS:
        return {"ok": False, "error": f"No tool named '{name}'. Tools: {', '.join(TOOLS)}"}
    schema, fn = TOOLS[name]
    try:
        result = fn(schema(**kwargs))
        return {"ok": True, "result": result}
    except ValidationError as e:
        msgs = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'input'}: {err['msg']}" for err in e.errors())
        return {"ok": False, "error": f"Validation error: {msgs}"}
    except Exception as e:  
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


# REFLECTION MEMORY

MEMORY_PATH = Path("reflection_notes.json")


def save_note(topic: str, note: str, path: Path = MEMORY_PATH, max_notes: int = 50) -> None:
    notes = json.loads(path.read_text()) if path.exists() else []
    notes.append({"topic": topic, "note": note})
    path.write_text(json.dumps(notes[-max_notes:], indent=2)) 


def get_notes(question: str, path: Path = MEMORY_PATH) -> list[str]:
    """Return notes whose topic word appears in the question (simple keyword retrieval)."""
    if not path.exists():
        return []
    q = question.lower()
    return [n["note"] for n in json.loads(path.read_text()) if n["topic"].lower() in q]
