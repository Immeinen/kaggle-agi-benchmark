"""Thumbnail v2 — simpler, palette-friendly design.

Big bold statement + bar chart showing the discriminative pattern. Uses flat
colors that compress well with PNG palette encoding.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches

DPI = 200
W_IN, H_IN = 5.6, 2.8

fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 560)
ax.set_ylim(0, 280)
ax.axis("off")

# Background
bg = patches.Rectangle((0, 0), 560, 280, facecolor="#0E1116", edgecolor="none")
ax.add_patch(bg)

# Top accent
accent = patches.Rectangle((0, 272), 560, 8, facecolor="#F5C518", edgecolor="none")
ax.add_patch(accent)

# Title
ax.text(28, 228, "METACOGNITION FROM REAL FAILURE",
        color="#FFFFFF", fontsize=14, fontweight="bold", family="DejaVu Sans")

ax.text(28, 202, "Three frontier models cluster at 0.67.",
        color="#9BA3B0", fontsize=9, family="DejaVu Sans")
ax.text(28, 186, "Each fails a different metacognitive task.",
        color="#9BA3B0", fontsize=9, family="DejaVu Sans")

# Three-column block: each column shows model name, score, the task it fails
columns = [
    ("Claude Opus 4.6",  "FAILS:", "REASONING AUDIT"),
    ("Gemini 2.5 Flash", "FAILS:", "RULE ADHERENCE"),
    ("GPT-5.4",          "FAILS:", "JUDGMENT CALIB."),
]

col_w = 165
col_gap = 10
start_x = 28
top_y = 150
block_h = 120

for i, (model, label, failure) in enumerate(columns):
    x = start_x + i * (col_w + col_gap)
    # Card background
    card = patches.FancyBboxPatch(
        (x, 20), col_w, block_h,
        boxstyle="round,pad=0,rounding_size=6",
        facecolor="#1C2230", edgecolor="#2A303A", linewidth=0.8,
    )
    ax.add_patch(card)
    # Score
    ax.text(x + col_w / 2, 120, "0.67",
            color="#F5C518", fontsize=17, fontweight="bold", ha="center")
    # Model name
    ax.text(x + col_w / 2, 95, model,
            color="#E6E9EF", fontsize=8.5, ha="center", fontweight="bold")
    # Separator line
    ax.plot([x + 15, x + col_w - 15], [78, 78], color="#2A303A", linewidth=0.8)
    # FAILS label
    ax.text(x + col_w / 2, 58, label,
            color="#6C7785", fontsize=6.5, ha="center", fontweight="bold")
    # Failure type
    ax.text(x + col_w / 2, 38, failure,
            color="#F87171", fontsize=8, ha="center", fontweight="bold")

fig.savefig(
    "./thumbnail_v2.png",
    dpi=DPI,
    facecolor="#0E1116",
)

from PIL import Image
img = Image.open("./thumbnail_v2.png")
if img.size != (560, 280):
    img = img.resize((560, 280), Image.LANCZOS)
    img.save("./thumbnail_v2.png")

# Optimized variants
img_opt = Image.open("./thumbnail_v2.png").convert(
    "P", palette=Image.ADAPTIVE, colors=32
)
img_opt.save("./thumbnail_v2_opt.png", optimize=True)

import os
print(f"raw:  {os.path.getsize('./thumbnail_v2.png')} bytes")
print(f"opt:  {os.path.getsize('./thumbnail_v2_opt.png')} bytes")
