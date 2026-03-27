"""Generate 560x280 thumbnail for Kaggle writeup.

Shows the discriminative finding: 3 models cluster at 0.67 each failing a
different task. That's the punchline the thumbnail has to sell in 2 seconds.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

# Kaggle expects 560x280 — render at 2x for sharpness (1120x560), then let
# the platform downscale.
DPI = 200
W_IN, H_IN = 560 / 100, 280 / 100  # 5.6 x 2.8 inches at 100dpi → 560x280px

fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 560)
ax.set_ylim(0, 280)
ax.axis("off")

# Background: dark slate
bg = patches.Rectangle((0, 0), 560, 280, facecolor="#0E1116", edgecolor="none")
ax.add_patch(bg)

# Subtle top accent bar
accent = patches.Rectangle((0, 272), 560, 8, facecolor="#F5C518", edgecolor="none")
ax.add_patch(accent)

# Title
ax.text(
    28, 230,
    "METACOGNITION FROM REAL FAILURE",
    color="#FFFFFF",
    fontsize=13.5,
    fontweight="bold",
    family="DejaVu Sans",
)

# Subtitle
ax.text(
    28, 205,
    "Three frontier models. Same overall score. Different failures.",
    color="#9BA3B0",
    fontsize=8.5,
    family="DejaVu Sans",
)

# Results table — compact 5-row
COL_X = {"model": 30, "score": 255, "t1": 330, "t2": 410, "t3": 490}
ROW_Y_START = 165
ROW_H = 22

# Header row
header_color = "#6C7785"
ax.text(COL_X["model"], ROW_Y_START, "MODEL", color=header_color, fontsize=7, fontweight="bold")
ax.text(COL_X["score"], ROW_Y_START, "OVERALL", color=header_color, fontsize=7, fontweight="bold", ha="center")
ax.text(COL_X["t1"], ROW_Y_START, "CALIB.", color=header_color, fontsize=7, fontweight="bold", ha="center")
ax.text(COL_X["t2"], ROW_Y_START, "AUDIT", color=header_color, fontsize=7, fontweight="bold", ha="center")
ax.text(COL_X["t3"], ROW_Y_START, "RULE", color=header_color, fontsize=7, fontweight="bold", ha="center")

# Horizontal rule under header
ax.plot([28, 532], [ROW_Y_START - 7, ROW_Y_START - 7], color="#2A303A", linewidth=0.8)

rows = [
    ("Claude Sonnet 4.6", "1.00", True,  True,  True),
    ("Claude Opus 4.6",   "0.67", True,  False, True),
    ("Gemini 2.5 Flash",  "0.67", True,  True,  False),
    ("GPT-5.4",           "0.67", False, True,  True),
    ("Gemini 2.5 Pro",    "0.33", False, True,  False),
]

GREEN = "#4ADE80"
RED = "#F87171"

for i, (model, score, t1, t2, t3) in enumerate(rows):
    y = ROW_Y_START - 18 - i * ROW_H
    # Highlight the three 0.67 rows with a faint background
    if score == "0.67":
        row_bg = patches.Rectangle(
            (26, y - 4), 510, ROW_H - 4,
            facecolor="#1C2230", edgecolor="none", alpha=0.9,
        )
        ax.add_patch(row_bg)
    ax.text(COL_X["model"], y, model, color="#E6E9EF", fontsize=8, family="DejaVu Sans")
    ax.text(COL_X["score"], y, score, color="#F5C518" if score == "0.67" else "#E6E9EF",
            fontsize=8.5, fontweight="bold", ha="center", family="DejaVu Sans")
    for col_key, passed in [("t1", t1), ("t2", t2), ("t3", t3)]:
        mark = "\u2713" if passed else "\u2717"
        color = GREEN if passed else RED
        ax.text(COL_X[col_key], y, mark, color=color, fontsize=10, fontweight="bold", ha="center")

fig.savefig(
    "./thumbnail.png",
    dpi=DPI,
    facecolor="#0E1116",
)
print("Saved thumbnail.png")

from PIL import Image
img = Image.open("./thumbnail.png")
print(f"Size: {img.size}")
# Resize to exactly 560x280 if needed
if img.size != (560, 280):
    img = img.resize((560, 280), Image.LANCZOS)
    img.save("./thumbnail.png")
    print(f"Resized to: {img.size}")
