"""VecMatrix Lab - Linear Algebra Final Project.

Streamlit app with two main menus:
  1. Vector Operations and Visualization
  2. Geometric Transformations

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

# ----------------------------------------------------------------------------
# Konstanta
# ----------------------------------------------------------------------------
YELLOW = "#FFD60A"        # bright yellow (top of the gradient)
YELLOW_MID = "#FFE45C"
YELLOW_PALE = "#FFF5B5"
NAVY = "#1E3A8A"
CARD_BG = "#FFFCEB"       # cards and plots: very light yellow tint, keeps text crisp
MUTED = "#57534E"
COBALT = "#1D4ED8"
GRAPHITE = "#1C1917"
TEAL = "#0F766E"
AMBER = "#B45309"
SLATE = "#94A3B8"
RULE = "#E6CF63"
GRID = "#EFE7C2"

EPS = 1e-12            # threshold for zero vector / zero divisor
TOL = 1e-9             # comparison tolerance (perpendicular, parallel)
MAX_IMG_SIDE = 480     # longest side of the processed image (px)
MAX_CANVAS_SIDE = 720  # longest side of the transformed canvas (px)
MAX_UPLOAD_MB = 8
Image.MAX_IMAGE_PIXELS = 40_000_000

BASE_DIR = Path(__file__).resolve().parent

# --- EDIT THE GROUP DATA HERE -----------------------------------------------
# Put the photos in the "assets" folder (next to app.py). If a photo file is
# missing, a box with the initials is shown instead.
GROUP_NAME = "Group 8"
CLASS_NAME = "Class 4"
MEMBERS = [
    {"name": "Diant Eka Arianthy", "id": "004202500027", "photo": "assets/member1.jpeg"},
    {"name": "Nadzifa Khaerunnisa", "id": "004202500121", "photo": "assets/member2.jpg"},
    {"name": "Stefanus Bornok Pavel Simbolon", "id": "004202500058", "photo": "assets/member3.jpg"},
]
# -----------------------------------------------------------------------------

MENU_HOME = "Home"
MENU_GROUP = "Our Group"
MENU_VECTOR = "Vector Operations and Visualization"
MENU_TRANSFORM = "Geometric Transformations"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,700&display=swap');

.stApp {{
    background: linear-gradient(165deg, {YELLOW} 0%, {YELLOW_MID} 28%, {YELLOW_PALE} 62%, #FFFFFF 100%) fixed !important;
    color: {GRAPHITE};
}}
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp li {{
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{
    max-width: 1180px; margin-top: 1.4rem; margin-bottom: 2rem;
    padding: 2.2rem 2.4rem 3rem 2.4rem !important;
    background: rgba(255, 255, 255, 0.95); border: 1px solid {RULE}; border-radius: 8px;
    box-shadow: 0 8px 28px rgba(120, 90, 0, 0.14);
}}
@media (max-width: 640px) {{
    .block-container {{ margin-top: .4rem; padding: 1.2rem 1rem 2rem 1rem !important; }}
}}

h1, h2, h3, h4 {{
    font-family: 'Newsreader', Georgia, serif !important;
    color: {GRAPHITE};
    letter-spacing: -0.01em;
}}
h1 {{
    font-weight: 700 !important; font-size: 2.35rem !important;
    border-bottom: 4px solid {YELLOW}; padding-bottom: .45rem !important; margin-bottom: .6rem;
}}
h3 {{ font-weight: 700 !important; font-size: 1.3rem !important; margin-top: .4rem; }}
h4 {{ font-weight: 700 !important; font-size: 1.1rem !important; }}

section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {YELLOW} 0%, {YELLOW_MID} 45%, {YELLOW_PALE} 100%) !important;
    border-right: 1px solid {RULE};
}}
section[data-testid="stSidebar"] > div:first-child {{ background: transparent !important; }}
.brand {{ font-family: 'Newsreader', Georgia, serif; font-weight: 700; font-size: 1.7rem;
          color: {NAVY}; line-height: 1.1; }}
.brand-sub {{ color: {MUTED}; font-size: .88rem; margin: .25rem 0 1.1rem 0; }}

[class*="st-key-card"] {{
    background: {CARD_BG}; border: 1px solid {RULE}; border-radius: 4px;
    padding: 1.1rem 1.3rem; margin-bottom: 1rem;
}}
.st-key-card_result {{ border-left: 4px solid {COBALT}; }}

.stButton > button {{
    background: transparent; color: {COBALT}; border: 1px solid {COBALT};
    border-radius: 3px; font-weight: 500;
}}
.stButton > button:hover {{ background: {COBALT}; color: #FFFFFF; border-color: {COBALT}; }}

[data-testid="stExpander"] {{ border: 1px solid {RULE}; border-radius: 4px; background: {CARD_BG}; }}
.note {{ color: {MUTED}; font-size: .92rem; }}
table {{ font-size: .93rem; }}
</style>
"""


# ----------------------------------------------------------------------------
# Number and LaTeX formatting helpers
# ----------------------------------------------------------------------------
def fmt(x: float, nd: int = 4) -> str:
    """Number -> compact string (no trailing zeros, no '-0')."""
    x = float(x)
    if not np.isfinite(x):
        return r"\text{infinity}"
    r = round(x, nd)
    if r == 0:
        return "0"
    return f"{r:.{nd}f}".rstrip("0").rstrip(".")


def fmtp(x: float, nd: int = 4) -> str:
    """Like fmt, but negative numbers are wrapped in parentheses."""
    s = fmt(x, nd)
    return f"({s})" if s.startswith("-") else s


def col(items: list[str]) -> str:
    return r"\begin{pmatrix}" + r"\\".join(items) + r"\end{pmatrix}"


def vtex(v) -> str:
    return col([fmt(x) for x in v])


def sym_col(template: str, dim: int) -> str:
    """Symbolic column; '{i}' is replaced by the component index (1..dim)."""
    return col([template.replace("{i}", str(i + 1)) for i in range(dim)])


def mat_tex(M: np.ndarray) -> str:
    rows = [" & ".join(fmt(v) for v in row) for row in M]
    return r"\begin{bmatrix}" + r"\\".join(rows) + r"\end{bmatrix}"


def show_plot(fig: go.Figure, key: str) -> None:
    cfg = {"displaylogo": False}
    try:
        st.plotly_chart(fig, width="stretch", key=key, config=cfg, theme=None)
    except Exception:  # older Streamlit versions
        st.plotly_chart(fig, use_container_width=True, key=key, config=cfg, theme=None)


def show_image(img: Image.Image, caption: str | None = None) -> None:
    try:
        st.image(img, caption=caption, width="stretch")
    except Exception:  # older Streamlit versions
        st.image(img, caption=caption, use_container_width=True)


# ----------------------------------------------------------------------------
# MENU 1 - Vector operations
# ----------------------------------------------------------------------------
@dataclass
class OpResult:
    formula: str
    steps: list = field(default_factory=list)
    final: str = ""
    notes: list = field(default_factory=list)
    items: list = field(default_factory=list)
    error: str | None = None


def vec_item(v, name, color, o=None, dash=None, arrow=True, legend=True) -> dict:
    v = np.asarray(v, float)
    o = np.zeros(len(v)) if o is None else np.asarray(o, float)
    return dict(kind="vec", v=v, o=o, name=name, color=color, dash=dash, arrow=arrow, legend=legend)


def line_item(pts, name, color, dash="dot", legend=False) -> dict:
    return dict(kind="line", pts=np.asarray(pts, float), name=name, color=color, dash=dash, legend=legend)


def mesh_item(verts, name, color) -> dict:
    return dict(kind="mesh", verts=np.asarray(verts, float), name=name, color=color)


def arc_points(a: np.ndarray, b: np.ndarray, n: int = 40):
    """Circular arc (slerp) from direction a to direction b; None if parallel."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < EPS or nb < EPS:
        return None
    ua, ub = a / na, b / nb
    th = float(np.arccos(np.clip(ua @ ub, -1.0, 1.0)))
    s = np.sin(th)
    if s < 1e-9:
        return None
    r = 0.35 * min(na, nb)
    t = np.linspace(0, 1, n)[:, None]
    return r * (np.sin((1 - t) * th) * ua + np.sin(t * th) * ub) / s


def op_add(A, B, k, dim) -> OpResult:
    R = A + B
    steps = [
        f"{vtex(A)}+{vtex(B)}",
        "=" + col([f"{fmt(a)}+{fmtp(b)}" for a, b in zip(A, B)]),
        "=" + vtex(R),
    ]
    items = [
        vec_item(A, "A", COBALT),
        vec_item(B, "B", GRAPHITE),
        vec_item(B, "B (shifted to the tip of A)", SLATE, o=A, dash="dash", arrow=False, legend=False),
        vec_item(A, "A (shifted to the tip of B)", SLATE, o=B, dash="dash", arrow=False, legend=False),
        vec_item(R, "A + B", TEAL),
    ]
    notes = ["The dashed lines complete the parallelogram; its diagonal is A + B (parallelogram rule)."]
    return OpResult(r"\vec{A}+\vec{B}=" + sym_col("a_{i}+b_{i}", dim), steps,
                    r"\vec{A}+\vec{B}=" + vtex(R), notes, items)


def op_sub(A, B, k, dim) -> OpResult:
    R = A - B
    steps = [
        f"{vtex(A)}-{vtex(B)}",
        "=" + col([f"{fmt(a)}-{fmtp(b)}" for a, b in zip(A, B)]),
        "=" + vtex(R),
    ]
    items = [
        vec_item(A, "A", COBALT),
        vec_item(B, "B", GRAPHITE),
        vec_item(R, "A - B", TEAL),
        vec_item(R, "A - B (from the tip of B to the tip of A)", SLATE, o=B, dash="dash", arrow=False, legend=False),
    ]
    notes = ["A - B is the vector pointing from the tip of B to the tip of A (dashed line)."]
    return OpResult(r"\vec{A}-\vec{B}=" + sym_col("a_{i}-b_{i}", dim), steps,
                    r"\vec{A}-\vec{B}=" + vtex(R), notes, items)


def op_scalar(A, B, k, dim) -> OpResult:
    R = k * A
    steps = [
        f"{fmtp(k)}\\cdot{vtex(A)}",
        "=" + col([f"{fmtp(k)}\\cdot{fmtp(a)}" for a in A]),
        "=" + vtex(R),
    ]
    notes = [f"The length becomes |k|·|A| = {fmt(abs(k))} × {fmt(np.linalg.norm(A))} = {fmt(np.linalg.norm(R))}."]
    if abs(k) < EPS:
        notes.append("k = 0 gives the zero vector (it has no direction).")
    elif k < 0:
        notes.append("A negative k reverses the direction of the vector.")
    elif abs(k) < 1:
        notes.append("0 < k < 1 shortens the vector without changing its direction.")
    elif abs(k - 1) > TOL:
        notes.append("k > 1 lengthens the vector without changing its direction.")
    items = [vec_item(A, "A", COBALT), vec_item(R, "k·A", TEAL)]
    return OpResult(r"k\,\vec{A}=" + sym_col("k\\,a_{i}", dim), steps,
                    r"k\,\vec{A}=" + vtex(R), notes, items)


def op_dot(A, B, k, dim) -> OpResult:
    d = float(A @ B)
    terms = "+".join(f"a_{i + 1}b_{i + 1}" for i in range(dim))
    steps = [
        " + ".join(f"{fmtp(a)}\\cdot{fmtp(b)}" for a, b in zip(A, B)),
        "= " + " + ".join(fmtp(a * b) for a, b in zip(A, B)),
        "= " + fmt(d),
    ]
    nA, nB = np.linalg.norm(A), np.linalg.norm(B)
    notes = []
    if nA < EPS or nB < EPS:
        notes.append("One of the vectors is the zero vector, so the dot product is 0.")
    elif abs(d) <= TOL * max(1.0, nA * nB):
        notes.append("Result 0: the two vectors are perpendicular (orthogonal).")
    elif d > 0:
        notes.append("Positive result: the angle between the vectors is acute (< 90°).")
    else:
        notes.append("Negative result: the angle between the vectors is obtuse (> 90°).")
    items = [vec_item(A, "A", COBALT), vec_item(B, "B", GRAPHITE)]
    if nB > EPS and nA > EPS:
        p = (d / (B @ B)) * B
        items += [
            line_item([np.zeros(dim), p], "projection of A onto B", TEAL, dash="dash", legend=True),
            line_item([p, A], "perpendicular line", SLATE),
        ]
        arc = arc_points(A, B)
        if arc is not None:
            items.append(line_item(arc, "angle θ", AMBER, dash="solid", legend=True))
    return OpResult(r"\vec{A}\cdot\vec{B}=" + terms + r"=|\vec{A}||\vec{B}|\cos\theta",
                    steps, r"\vec{A}\cdot\vec{B}=" + fmt(d), notes, items)


def op_cross(A, B, k, dim) -> OpResult:
    a1, a2, a3 = A
    b1, b2, b3 = B
    C = np.cross(A, B)
    formula = (r"\vec{A}\times\vec{B}=\begin{vmatrix}\hat{i}&\hat{j}&\hat{k}\\"
               r"a_1&a_2&a_3\\b_1&b_2&b_3\end{vmatrix}"
               r"=\begin{pmatrix}a_2b_3-a_3b_2\\a_3b_1-a_1b_3\\a_1b_2-a_2b_1\end{pmatrix}")
    s1 = (r"\vec{A}\times\vec{B}=\begin{vmatrix}\hat{i}&\hat{j}&\hat{k}\\"
          f"{fmt(a1)}&{fmt(a2)}&{fmt(a3)}\\\\{fmt(b1)}&{fmt(b2)}&{fmt(b3)}\\end{{vmatrix}}")
    s2 = "=" + col([
        f"{fmtp(a2)}{fmtp(b3)}-{fmtp(a3)}{fmtp(b2)}",
        f"{fmtp(a3)}{fmtp(b1)}-{fmtp(a1)}{fmtp(b3)}",
        f"{fmtp(a1)}{fmtp(b2)}-{fmtp(a2)}{fmtp(b1)}",
    ])
    steps = [s1, s2, "=" + vtex(C)]
    area = float(np.linalg.norm(C))
    notes = [f"The length |A × B| = {fmt(area)} equals the area of the parallelogram spanned by A and B."]
    if area <= TOL * max(1.0, np.linalg.norm(A) * np.linalg.norm(B)):
        notes.append("Zero vector result: A and B are parallel (or one of them is the zero vector), so they do not span a plane.")
    else:
        notes.append(f"Orthogonality check: A·(A×B) = {fmt(A @ C)} and B·(A×B) = {fmt(B @ C)}, "
                     "so A × B is perpendicular to both A and B (its direction follows the right-hand rule).")
    items = [
        mesh_item([np.zeros(3), A, A + B, B], "parallelogram plane", COBALT),
        vec_item(A, "A", COBALT),
        vec_item(B, "B", GRAPHITE),
        vec_item(C, "A × B", TEAL),
    ]
    return OpResult(formula, steps, r"\vec{A}\times\vec{B}=" + vtex(C), notes, items)


def op_magnitude(A, B, k, dim) -> OpResult:
    sq = "+".join(f"a_{i + 1}^2" for i in range(dim))
    steps, finals, items, notes = [], [], [], []
    for sym, v, color in (("A", A, COBALT), ("B", B, GRAPHITE)):
        s = float(v @ v)
        n = float(np.sqrt(s))
        inner = "+".join(f"{fmtp(x)}^2" for x in v)
        steps.append(f"|\\vec{{{sym}}}|=\\sqrt{{{inner}}}=\\sqrt{{{fmt(s)}}}={fmt(n)}")
        finals.append(f"|\\vec{{{sym}}}|={fmt(n)}")
        items.append(vec_item(v, sym, color))
        if n < EPS:
            notes.append(f"Vector {sym} is the zero vector: its length is 0 and it has no unit vector.")
        else:
            items.append(vec_item(v / n, f"unit vector {sym}", SLATE, dash="dash", arrow=False, legend=False))
    notes.append("The short dashed lines show the unit vector (length 1) pointing in the same direction as each vector.")
    return OpResult(r"|\vec{A}|=\sqrt{" + sq + "}", steps, r",\quad ".join(finals), notes, items)


def op_angle(A, B, k, dim) -> OpResult:
    d = float(A @ B)
    nA, nB = float(np.linalg.norm(A)), float(np.linalg.norm(B))
    formula = r"\cos\theta=\dfrac{\vec{A}\cdot\vec{B}}{|\vec{A}|\,|\vec{B}|},\qquad \theta=\arccos(\cos\theta)"
    items = [vec_item(A, "A", COBALT), vec_item(B, "B", GRAPHITE)]
    steps = [
        f"\\vec{{A}}\\cdot\\vec{{B}}={fmt(d)}",
        f"|\\vec{{A}}|={fmt(nA)},\\quad |\\vec{{B}}|={fmt(nB)}",
    ]
    if nA < EPS or nB < EPS:
        return OpResult(formula, steps, error=(
            "The angle is undefined because one of the vectors is the zero vector "
            "(the denominator |A||B| = 0). Change one of the vectors so it is not zero."), items=items)
    c_raw = d / (nA * nB)
    c = float(np.clip(c_raw, -1.0, 1.0))
    th = float(np.arccos(c))
    deg = float(np.degrees(th))
    steps.append(f"\\cos\\theta=\\dfrac{{{fmt(d)}}}{{{fmt(nA)}\\cdot{fmt(nB)}}}={fmt(c, 6)}")
    steps.append(f"\\theta=\\arccos({fmt(c, 6)})={fmt(deg)}^\\circ")
    notes = []
    if abs(c_raw) > 1:
        notes.append("The value of cos θ slightly left [-1, 1] due to rounding error; it was clipped to [-1, 1] before arccos.")
    if np.isclose(deg, 90, atol=1e-6):
        notes.append("θ = 90°: the two vectors are perpendicular.")
    elif np.isclose(deg, 0, atol=1e-6):
        notes.append("θ = 0°: the two vectors are parallel and point the same way.")
    elif np.isclose(deg, 180, atol=1e-6):
        notes.append("θ = 180°: the two vectors are parallel and point in opposite directions.")
    arc = arc_points(A, B)
    if arc is not None:
        items.append(line_item(arc, "angle θ", AMBER, dash="solid", legend=True))
    return OpResult(formula, steps, f"\\theta={fmt(deg)}^\\circ\\;\\left(={fmt(th)}\\text{{ rad}}\\right)", notes, items)


def op_projection(A, B, k, dim) -> OpResult:
    d = float(A @ B)
    bb = float(B @ B)
    formula = r"\operatorname{proj}_{\vec{B}}\vec{A}=\dfrac{\vec{A}\cdot\vec{B}}{\vec{B}\cdot\vec{B}}\,\vec{B}"
    items = [vec_item(A, "A", COBALT), vec_item(B, "B", GRAPHITE)]
    steps = [f"\\vec{{A}}\\cdot\\vec{{B}}={fmt(d)},\\quad \\vec{{B}}\\cdot\\vec{{B}}={fmt(bb)}"]
    if bb < EPS ** 2 or np.sqrt(bb) < EPS:
        return OpResult(formula, steps, error=(
            "Projection onto the zero vector is undefined because B·B = 0 (division by zero). "
            "Choose a B that is not the zero vector."), items=items)
    s = d / bb
    P = s * B
    perp = A - P
    steps.append(f"\\dfrac{{{fmt(d)}}}{{{fmt(bb)}}}={fmt(s, 6)}")
    steps.append(f"\\operatorname{{proj}}_{{\\vec{{B}}}}\\vec{{A}}={fmtp(s, 6)}\\cdot{vtex(B)}={vtex(P)}")
    comp = d / np.sqrt(bb)
    notes = [
        f"Scalar projection (component of A along B) = A·B / |B| = {fmt(comp)}.",
        "The dashed orange line is the component of A perpendicular to B (A − projection).",
    ]
    if np.linalg.norm(P) < TOL:
        notes.append("The projection is the zero vector because A is perpendicular to B.")
    items += [
        vec_item(P, "proj_B A", TEAL),
        vec_item(perp, "A − proj", AMBER, o=P, dash="dash", arrow=False, legend=True),
    ]
    return OpResult(formula, steps,
                    r"\operatorname{proj}_{\vec{B}}\vec{A}=" + vtex(P), notes, items)


@dataclass
class OpSpec:
    fn: callable
    needs_b: bool = True
    needs_k: bool = False
    only_3d: bool = False


OPS: dict[str, OpSpec] = {
    "Vector addition": OpSpec(op_add),
    "Vector subtraction": OpSpec(op_sub),
    "Scalar multiplication": OpSpec(op_scalar, needs_b=False, needs_k=True),
    "Dot product": OpSpec(op_dot),
    "Cross product": OpSpec(op_cross, only_3d=True),
    "Vector magnitude": OpSpec(op_magnitude),
    "Angle between two vectors": OpSpec(op_angle),
    "Vector projection": OpSpec(op_projection),
}

DEFAULTS = dict(a1=3.0, a2=2.0, a3=1.0, b1=1.0, b2=4.0, b3=2.0, k=2.0)
PRESETS = {
    "general": dict(a1=3.0, a2=2.0, a3=1.0, b1=1.0, b2=4.0, b3=2.0, k=2.0),
    "perp": dict(a1=2.0, a2=3.0, a3=0.0, b1=-3.0, b2=2.0, b3=0.0, k=-1.0),
    "zero": dict(a1=3.0, a2=4.0, a3=2.0, b1=0.0, b2=0.0, b3=0.0, k=0.0),
}


def apply_preset(name: str) -> None:
    st.session_state.update(PRESETS[name])


def build_figure(items: list[dict], dim: int) -> go.Figure:
    """Draw all items on axes with equal scaling (1:1(:1))."""
    fig = go.Figure()
    pts = [np.zeros(dim)]
    for it in items:
        if it["kind"] == "vec":
            pts += [it["o"], it["o"] + it["v"]]
        elif it["kind"] == "line":
            pts += list(it["pts"])
        else:
            pts += list(it["verts"])
    P = np.array(pts, float)
    lo, hi = min(float(P.min()), 0.0), max(float(P.max()), 0.0)
    if hi - lo < 1e-9:
        lo, hi = -1.0, 1.0
    pad = 0.14 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    rng = [lo, hi]

    for it in items:  # planes first so they sit behind the vectors
        if it["kind"] == "mesh":
            V = it["verts"]
            fig.add_trace(go.Mesh3d(
                x=V[:, 0], y=V[:, 1], z=V[:, 2], i=[0, 0], j=[1, 2], k=[2, 3],
                color=it["color"], opacity=0.18, name=it["name"], showlegend=True, hoverinfo="skip"))

    for it in items:
        c = it["color"]
        if it["kind"] == "line":
            p = it["pts"]
            common = dict(mode="lines", line=dict(color=c, width=3 if dim == 2 else 5, dash=it["dash"]),
                          name=it["name"], showlegend=it["legend"], hoverinfo="skip")
            if dim == 2:
                fig.add_trace(go.Scatter(x=p[:, 0], y=p[:, 1], **common))
            else:
                fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], **common))
        elif it["kind"] == "vec":
            o, v, name = it["o"], it["v"], it["name"]
            t = o + v
            n = float(np.linalg.norm(v))
            hover = f"{name}: (" + ", ".join(fmt(x) for x in v) + ")<extra></extra>"
            dash = it["dash"] or "solid"
            if dim == 2:
                fig.add_trace(go.Scatter(
                    x=[o[0], t[0]], y=[o[1], t[1]], mode="lines+markers",
                    line=dict(color=c, width=3, dash=dash), marker=dict(size=[0, 7], color=c),
                    name=name, showlegend=it["legend"], hovertemplate=hover))
                if it["arrow"] and n > EPS:
                    fig.add_annotation(x=t[0], y=t[1], ax=o[0], ay=o[1], xref="x", yref="y",
                                       axref="x", ayref="y", showarrow=True, text="",
                                       arrowhead=2, arrowsize=1.1, arrowwidth=3, arrowcolor=c)
            else:
                fig.add_trace(go.Scatter3d(
                    x=[o[0], t[0]], y=[o[1], t[1]], z=[o[2], t[2]], mode="lines+markers",
                    line=dict(color=c, width=6, dash=dash), marker=dict(size=[0, 3], color=c),
                    name=name, showlegend=it["legend"], hovertemplate=hover))
                if it["arrow"] and n > EPS:
                    u = v / n
                    fig.add_trace(go.Cone(
                        x=[t[0]], y=[t[1]], z=[t[2]], u=[u[0]], v=[u[1]], w=[u[2]],
                        anchor="tip", sizemode="absolute", sizeref=0.12 * (hi - lo),
                        showscale=False, colorscale=[[0, c], [1, c]], hoverinfo="skip", showlegend=False))

    font = dict(family="IBM Plex Sans, sans-serif", color=GRAPHITE, size=13)
    legend = dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0)
    if dim == 2:
        axis = dict(range=rng, gridcolor=GRID, zerolinecolor=GRAPHITE, zerolinewidth=1.5,
                    linecolor=RULE, mirror=True, ticks="outside")
        fig.update_layout(
            xaxis=dict(title="x", **axis),
            yaxis=dict(title="y", scaleanchor="x", scaleratio=1, constrain="domain", **axis),
            height=520)
    else:
        axis = dict(range=rng, backgroundcolor=CARD_BG, gridcolor=GRID,
                    zerolinecolor=GRAPHITE, showspikes=False)
        fig.update_layout(
            scene=dict(xaxis=dict(title="x", **axis), yaxis=dict(title="y", **axis),
                       zaxis=dict(title="z", **axis), aspectmode="cube",
                       camera=dict(eye=dict(x=1.55, y=1.35, z=0.95))),
            height=560)
    fig.update_layout(paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG, font=font, legend=legend,
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def page_vectors() -> None:
    st.title(MENU_VECTOR)
    st.markdown("Enter the vector components, choose an operation, then read the formula, substitution, result, and graph. "
                "The graph axes use equal scaling, so lengths and angles are not distorted.")

    for key, val in DEFAULTS.items():
        st.session_state.setdefault(key, val)

    with st.container(key="card_inputs"):
        c_op, c_dim = st.columns([2, 1])
        op = c_op.selectbox("Operation", list(OPS), key="op")
        spec = OPS[op]
        if spec.only_3d:
            c_dim.markdown("**Dimension**")
            c_dim.markdown("3D (required for the cross product)")
            dim = 3
        else:
            dim = 3 if c_dim.radio("Dimension", ["2D", "3D"], horizontal=True, key="dim") == "3D" else 2

        st.markdown("**Quick presets**")
        p1, p2, p3, _ = st.columns([1, 1, 1, 2])
        p1.button("General example", on_click=apply_preset, args=("general",), key="pre_general")
        p2.button("Perpendicular", on_click=apply_preset, args=("perp",), key="pre_perp")
        p3.button("Zero vector", on_click=apply_preset, args=("zero",), key="pre_zero")
        st.caption("Perpendicular: A = (2, 3, 0), B = (−3, 2, 0). "
                   "Zero vector: B = (0, 0, 0), to test division-by-zero handling.")

        left, right = st.columns(2)
        labels = ["x", "y", "z"][:dim]
        with left:
            st.markdown("**Vector A**")
            cs = st.columns(dim)
            for i, lab in enumerate(labels):
                cs[i].number_input(lab, key=f"a{i + 1}", min_value=-1000.0, max_value=1000.0,
                                   step=0.5, format="%.3f")
        with right:
            if spec.needs_b:
                st.markdown("**Vector B**")
                cs = st.columns(dim)
                for i, lab in enumerate(labels):
                    cs[i].number_input(lab, key=f"b{i + 1}", min_value=-1000.0, max_value=1000.0,
                                       step=0.5, format="%.3f")
            if spec.needs_k:
                st.markdown("**Scalar k**")
                st.number_input("k", key="k", min_value=-1000.0, max_value=1000.0,
                                step=0.5, format="%.3f")

    ss = st.session_state
    A = np.array([ss.a1, ss.a2, ss.a3][:dim], float)
    B = np.array([ss.b1, ss.b2, ss.b3][:dim], float)
    k = float(ss.k)

    try:
        res = spec.fn(A, B, k, dim)
    except Exception as exc:  # last safety net
        st.error(f"An error occurred while computing: {exc}")
        return

    col_l, col_r = st.columns([1, 1.25], gap="large")
    with col_l:
        st.markdown("### Formula")
        st.latex(res.formula)
        if res.steps:
            st.markdown("### Substitution")
            for s in res.steps:
                st.latex(s)
        with st.container(key="card_result"):
            st.markdown("### Result")
            if res.error:
                st.warning(res.error)
            else:
                st.latex(res.final)
            for n in res.notes:
                st.markdown(f"<span class='note'>• {n}</span>", unsafe_allow_html=True)
    with col_r:
        st.markdown("### Interactive graph")
        show_plot(build_figure(res.items, dim), key=f"plot_{op}_{dim}")
        st.caption("Rotate, pan, and zoom the graph with the mouse. Click a legend entry to hide an element.")


# ----------------------------------------------------------------------------
# MENU 2 - Geometric transformations
# ----------------------------------------------------------------------------
GRID_IMG = "Coordinate grid with letter F"
PATTERN_IMG = "Geometric pattern"
BUILTIN = [GRID_IMG, PATTERN_IMG]

T_ROT, T_SCALE, T_REFL, T_SHEAR, T_TRANS = "Rotation", "Scaling", "Reflection", "Shearing", "Translation"


def _corner_markers(d: ImageDraw.ImageDraw, W: int, H: int, s: int = 30) -> None:
    d.rectangle([0, 0, s, s], fill=COBALT)                  # top left
    d.rectangle([W - s, 0, W, s], fill=GRAPHITE)            # top right
    d.rectangle([W - s, H - s, W, H], fill=TEAL)            # bottom right
    d.rectangle([0, H - s, s, H], fill=AMBER)               # bottom left


@st.cache_data(show_spinner=False)
def make_synthetic(name: str) -> Image.Image:
    W, H = 420, 320
    img = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(img)
    if name == GRID_IMG:
        d.rectangle([W // 2, 0, W, H // 2], fill="#FFF3C4")
        for x in range(0, W + 1, 20):
            d.line([(x, 0), (x, H)], fill="#AAB4C6" if x % 100 == 0 else "#DDE2EA", width=1)
        for y in range(0, H + 1, 20):
            d.line([(0, y), (W, y)], fill="#AAB4C6" if y % 100 == 0 else "#DDE2EA", width=1)
        d.line([(0, H // 2), (W, H // 2)], fill=GRAPHITE, width=2)
        d.line([(W // 2, 0), (W // 2, H)], fill=GRAPHITE, width=2)
        # asymmetric letter F: makes rotation and reflection easy to see
        d.rectangle([250, 40, 276, 140], fill=COBALT)
        d.rectangle([250, 40, 336, 64], fill=COBALT)
        d.rectangle([250, 84, 312, 106], fill=COBALT)
    else:
        cx, cy = W // 2, H // 2
        for r, fill in zip((150, 120, 90, 60, 30), ("#FFEFB0", "#FFFFFF", "#FFEFB0", "#FFFFFF", "#FFEFB0")):
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=GRAPHITE, width=2)
        for a in np.arange(0, 2 * np.pi, np.pi / 8):
            d.line([(cx, cy), (cx + 150 * np.cos(a), cy + 150 * np.sin(a))], fill=SLATE, width=1)
        d.polygon([(290, 60), (380, 60), (380, 150)], fill=COBALT)
        d.rectangle([40, 190, 130, 270], outline=TEAL, width=5)
        d.line([(0, cy), (W, cy)], fill=GRAPHITE, width=2)
        d.line([(cx, 0), (cx, H)], fill=GRAPHITE, width=2)
    _corner_markers(d, W, H)
    return img


@st.cache_data(show_spinner=False)
def load_uploaded(data: bytes) -> Image.Image:
    """Open an uploaded image, fix EXIF orientation, flatten transparency, downscale."""
    img = Image.open(io.BytesIO(data))
    try:
        img.draft("RGB", (MAX_IMG_SIDE * 2, MAX_IMG_SIDE * 2))  # speed up large JPEGs
    except Exception:
        pass
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        img = bg.convert("RGB")
    else:
        img = img.convert("RGB")
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    img.thumbnail((MAX_IMG_SIDE, MAX_IMG_SIDE), resample)
    return img


# --- 3x3 homogeneous matrices (origin = image center, y axis pointing up) ---
def m_rotation(deg: float) -> np.ndarray:
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def m_scaling(sx: float, sy: float) -> np.ndarray:
    return np.diag([sx, sy, 1.0])


def m_shear(shx: float, shy: float) -> np.ndarray:
    return np.array([[1, shx, 0], [shy, 1, 0], [0, 0, 1]], float)


def m_translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)


REFLECTIONS = {
    "About the x-axis  (y → −y)": np.diag([1.0, -1.0, 1.0]),
    "About the y-axis  (x → −x)": np.diag([-1.0, 1.0, 1.0]),
    "About the line y = x": np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], float),
    "About the line y = −x": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]], float),
    "About the origin (center)": np.diag([-1.0, -1.0, 1.0]),
}


def warp_image(img: Image.Image, M: np.ndarray, show_frame: bool = True):
    """Apply M (Cartesian coordinates centered on the image) to the image.

    The canvas is enlarged automatically so the whole result is visible. Returns None
    if the matrix is singular (the image collapses to a line/point).
    """
    if abs(np.linalg.det(M[:2, :2])) < 1e-9:
        return None
    w, h = img.size
    corners = np.array([[-w / 2, -h / 2, 1], [w / 2, -h / 2, 1], [w / 2, h / 2, 1], [-w / 2, h / 2, 1]], float).T
    moved = M @ corners
    xs = np.concatenate([corners[0], moved[0]])
    ys = np.concatenate([corners[1], moved[1]])
    margin = 0.04 * max(xs.max() - xs.min(), ys.max() - ys.min(), 1.0)
    xmin, xmax = xs.min() - margin, xs.max() + margin
    ymin, ymax = ys.min() - margin, ys.max() + margin
    bw, bh = xmax - xmin, ymax - ymin
    S = min(1.0, MAX_CANVAS_SIDE / max(bw, bh))
    W, H = max(1, int(np.ceil(bw * S))), max(1, int(np.ceil(bh * S)))

    to_cart = np.array([[1, 0, -w / 2], [0, -1, h / 2], [0, 0, 1]], float)
    from_cart = np.array([[S, 0, -xmin * S], [0, -S, ymax * S], [0, 0, 1]], float)
    full = from_cart @ M @ to_cart
    inv = np.linalg.inv(full)

    affine = getattr(Image, "Transform", Image).AFFINE
    bilinear = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
    out = img.convert("RGBA").transform((W, H), affine, tuple(inv[:2].ravel()), resample=bilinear)
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    canvas.alpha_composite(out)

    if show_frame:
        d = ImageDraw.Draw(canvas)
        pix = (from_cart @ corners)[:2].T
        d.line([tuple(p) for p in pix] + [tuple(pix[0])], fill=(29, 78, 216, 255), width=2)
        ox, oy = -xmin * S, ymax * S
        d.line([(ox - 7, oy), (ox + 7, oy)], fill=(30, 41, 59, 255), width=2)
        d.line([(ox, oy - 7), (ox, oy + 7)], fill=(30, 41, 59, 255), width=2)
    return canvas.convert("RGB")


def transform_controls(kind: str, w: int, h: int) -> dict:
    """Show the parameter controls and return the matrix, parameters, and symbolic formula."""
    if kind == T_ROT:
        ang = st.slider("Angle θ (degrees)", -360, 360, 30, 1, key="rot_deg",
                        help="Positive = counterclockwise.")
        return dict(
            M=m_rotation(ang),
            params=[("Angle θ", f"{ang}°"), ("Direction", "counterclockwise if θ > 0"),
                    ("Center of rotation", "image center")],
            sym=r"\begin{bmatrix}\cos\theta&-\sin\theta&0\\\sin\theta&\cos\theta&0\\0&0&1\end{bmatrix}")
    if kind == T_SCALE:
        uniform = st.checkbox("Uniform scale (s_x = s_y)", value=True, key="sc_uni")
        sx = st.slider("Scale factor s_x", 0.1, 3.0, 1.5, 0.05, key="sc_x")
        sy = sx if uniform else st.slider("Scale factor s_y", 0.1, 3.0, 0.7, 0.05, key="sc_y")
        return dict(
            M=m_scaling(sx, sy),
            params=[("s_x", fmt(sx)), ("s_y", fmt(sy)), ("Scaling center", "image center")],
            sym=r"\begin{bmatrix}s_x&0&0\\0&s_y&0\\0&0&1\end{bmatrix}")
    if kind == T_REFL:
        choice = st.radio("Reflection", list(REFLECTIONS), key="refl")
        return dict(
            M=REFLECTIONS[choice],
            params=[("Mirror", choice), ("Origin", "image center (y axis pointing up)")],
            sym=None)
    if kind == T_SHEAR:
        shx = st.slider("Horizontal shear sh_x", -1.5, 1.5, 0.5, 0.05, key="sh_x")
        shy = st.slider("Vertical shear sh_y", -1.5, 1.5, 0.0, 0.05, key="sh_y")
        return dict(
            M=m_shear(shx, shy),
            params=[("sh_x", fmt(shx)), ("sh_y", fmt(shy)), ("Center", "image center")],
            sym=r"\begin{bmatrix}1&sh_x&0\\sh_y&1&0\\0&0&1\end{bmatrix}")
    tx = st.slider("Translation t_x (pixels, + to the right)", -w, w, 60, 1, key="tr_x")
    ty = st.slider("Translation t_y (pixels, + upward)", -h, h, 40, 1, key="tr_y")
    return dict(
        M=m_translation(tx, ty),
        params=[("t_x", f"{tx} px"), ("t_y", f"{ty} px")],
        sym=r"\begin{bmatrix}1&0&t_x\\0&1&t_y\\0&0&1\end{bmatrix}")


def page_transform() -> None:
    st.title(MENU_TRANSFORM)
    st.markdown("Upload an image or use a built-in one, choose a transformation, then adjust its parameters. "
                "Each transformation is computed as a 3×3 homogeneous matrix multiplied by the point (x, y, 1).")

    with st.container(key="card_t_controls"):
        c1, c2 = st.columns([1, 1.15], gap="large")
        with c1:
            up = st.file_uploader("Upload an image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"], key="upload")
            builtin = st.selectbox("Built-in image (used when nothing is uploaded)", BUILTIN, key="builtin")
            show_frame = st.checkbox("Show the original frame and center point on the result", value=True, key="frame")
        img, source = None, ""
        if up is not None:
            if up.size > MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"The file is larger than {MAX_UPLOAD_MB} MB. Choose a smaller file.")
            else:
                try:
                    img, source = load_uploaded(up.getvalue()), f"Uploaded: {up.name}"
                except Exception:
                    st.error("The file could not be read as an image. Try another PNG or JPG file; using the built-in image instead.")
        if img is None:
            img, source = make_synthetic(builtin), f"Built-in: {builtin}"
        w, h = img.size
        with c2:
            kind = st.selectbox("Transformation", [T_ROT, T_SCALE, T_REFL, T_SHEAR, T_TRANS], key="tkind")
            ctrl = transform_controls(kind, w, h)

    M = ctrl["M"]
    result = warp_image(img, M, show_frame)

    i1, i2 = st.columns(2, gap="large")
    with i1:
        st.markdown("### Original Image")
        show_image(img, caption=f"{source} ({w} × {h} px)")
    with i2:
        st.markdown("### Transformed Image")
        if result is None:
            st.warning("Singular matrix (determinant ≈ 0): the image collapses to a line or a point. "
                       "Change the parameters so the determinant is not zero.")
        else:
            show_image(result, caption=f"{kind} result ({result.size[0]} × {result.size[1]} px)")

    m1, m2 = st.columns(2, gap="large")
    det = float(np.linalg.det(M[:2, :2]))
    with m1:
        st.markdown("### Transformation Parameters")
        rows = [("Transformation", kind)] + ctrl["params"] + [("Determinant (2×2)", fmt(det))]
        st.markdown("| Parameter | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows))
        if abs(det) >= 1e-9:
            st.caption(f"The image area changes by a factor of {fmt(abs(det))}"
                       + ("; the orientation is reversed (mirror image)." if det < 0 else "."))
    with m2:
        st.markdown("### Transformation Matrix")
        st.latex(r"\begin{pmatrix}x'\\y'\\1\end{pmatrix}=M\begin{pmatrix}x\\y\\1\end{pmatrix}")
        if ctrl["sym"]:
            st.latex("M=" + ctrl["sym"])
        st.latex("M=" + mat_tex(M))
        st.caption("The origin is at the image center and the y axis points up.")


# ----------------------------------------------------------------------------
# Team section
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_member_photo(path: str, mtime: float):
    """Member photo -> 320x320 square, or None if the file is unreadable.

    `mtime` is part of the cache key, so replacing the file refreshes the photo.
    """
    try:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return ImageOps.fit(img, (320, 320), centering=(0.5, 0.3))
    except Exception:
        return None


def find_photo(rel: str):
    """Locate a member photo. Tries the given path, then the same file name in
    assets/, assets/assets/ and the app folder, and common extensions."""
    base = Path(rel)
    stems = [base.with_suffix(ext).name for ext in ("", ".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")]
    folders = [BASE_DIR / base.parent, BASE_DIR / "assets", BASE_DIR / "assets" / "assets", BASE_DIR]
    for folder in folders:
        for name in stems:
            cand = folder / name
            if cand.is_file():
                return cand
    return None


def initials(name: str) -> str:
    parts = [p for p in name.split() if p]
    return "".join(p[0] for p in parts[:2]).upper() or "?"


def render_team() -> None:
    for start in range(0, len(MEMBERS), 4):
        cols = st.columns(4)
        for j, m in enumerate(MEMBERS[start:start + 4]):
            with cols[j]:
                with st.container(key=f"card_member_{start + j}"):
                    path = find_photo(m["photo"])
                    photo = load_member_photo(str(path), path.stat().st_mtime) if path else None
                    if photo is not None:
                        show_image(photo)
                    else:
                        st.markdown(
                            f"<div style='aspect-ratio:1;display:flex;align-items:center;justify-content:center;"
                            f"background:#FFE45C;border:1px solid {RULE};color:{COBALT};"
                            f"font-family:Newsreader,Georgia,serif;font-weight:700;font-size:2.6rem;'>"
                            f"{initials(m['name'])}</div>", unsafe_allow_html=True)
                    st.markdown(f"**{m['name']}**")
                    st.caption(f"Student ID {m['id']}")
                    if photo is None:
                        st.caption(f"Photo not found: {m['photo']}")


def go_to(menu: str) -> None:
    st.session_state["menu"] = menu


def page_home() -> None:
    st.title("VecMatrix Lab")
    st.markdown("#### Development and Deployment of an Interactive Web Application")
    st.markdown("Linear Algebra Final Project")

    st.markdown("### Introduction")
    st.markdown(
        "The objective of this project is to strengthen our understanding of Linear Algebra by integrating "
        "mathematical concepts, computational procedures, graphical visualization, and web application "
        "development. The application has two main menus: **Vector Operations and Visualization** and "
        "**Geometric Transformations**.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(key="card_home_vec"):
            st.markdown("### Vector Operations and Visualization")
            st.markdown(
                "Users enter vector components, perform operations, and visualize the results graphically. "
                "Available operations:\n"
                "- Vector addition\n- Vector subtraction\n- Scalar multiplication\n- Dot product\n"
                "- Cross product\n- Vector magnitude\n- Angle between two vectors\n- Vector projection")
            st.markdown("Each operation provides interactive input for the vector components and a 2D or 3D "
                        "graphical visualization. The cross product is implemented and visualized with "
                        "three-dimensional vectors.")
            st.button("Open this menu", on_click=go_to, args=(MENU_VECTOR,), key="go_vec")
    with c2:
        with st.container(key="card_home_tr"):
            st.markdown("### Geometric Transformations")
            st.markdown(
                "Shows how matrices can be used to perform geometric transformations. Users upload an image, "
                "select a transformation, and adjust its parameters. Available transformations:\n"
                "- Rotation\n- Scaling\n- Reflection\n- Shearing\n- Translation")
            st.markdown("For each transformation, the application displays the original image, the "
                        "transformation parameters, the transformation matrix, and the transformed image.")
            st.button("Open this menu", on_click=go_to, args=(MENU_TRANSFORM,), key="go_tr")

    st.markdown("### Tools and platforms")
    st.markdown(
        "| Tool | Purpose |\n|---|---|\n"
        "| Python | Implement mathematical operations and computational procedures |\n"
        "| Visual Studio Code (VS Code) | Develop, edit, test, and debug Python code |\n"
        "| Streamlit | Develop an interactive web application |\n"
        "| GitHub | Store and manage source code and supporting files |\n"
        "| Streamlit Community Cloud | Deploy the web application and make it accessible online |")


def page_group() -> None:
    st.title("Our Group")
    st.markdown(f"**{GROUP_NAME}** · **{CLASS_NAME}** · Linear Algebra Final Project")
    st.markdown("### Members")
    render_team()


# ----------------------------------------------------------------------------
# App shell
# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="VecMatrix Lab", page_icon="∑", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("<div class='brand'>VecMatrix Lab</div>"
                    "<div class='brand-sub'>An interactive linear algebra notebook</div>", unsafe_allow_html=True)
        menu = st.radio("Menu", [MENU_HOME, MENU_VECTOR, MENU_TRANSFORM, MENU_GROUP],
                        key="menu", label_visibility="collapsed")
        with st.expander("Quick Guide"):
            st.markdown(
                "- **Home** introduces the project; **Our Group** lists the team members and project links.\n"
                "- **Vector Operations**: choose an operation, enter the vector components, or click a preset. "
                "The cross product is always 3D.\n"
                "- **Geometric Transformations**: upload an image (or use a built-in one), choose a "
                "transformation, adjust the parameters, and read the matrix.\n"
                "- Plotly graphs can be rotated, panned, and zoomed.\n"
                "- Test edge cases with the *Perpendicular* and *Zero vector* presets."
            )

    try:
        if menu == MENU_HOME:
            page_home()
        elif menu == MENU_VECTOR:
            page_vectors()
        elif menu == MENU_TRANSFORM:
            page_transform()
        else:
            page_group()
    except Exception as exc:
        st.error(f"An unexpected error occurred: {exc}")


main()
