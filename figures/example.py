"""Figure 1. Put the two CC0 source photographs into a vector diagram."""
from io import BytesIO
import json

import matplotlib.pyplot as plt
import pymupdf


# Dimensions in PDF points, with the origin at the top left.
WIDTH, HEIGHT = 250, 152
PHOTO_LEFT = (0, 128)
PHOTO_WIDTH = 122
PHOTO_TOP, PHOTO_BOTTOM = 39.5, 116.5
TEXT, RELEVANT, NOISE = "#111111", "#0028CF", "#CE002F"


def draw(root, out):
    cfg = json.loads((root / "data" / "example.json").read_text(encoding="utf-8"))
    labels = cfg["labels"]
    if len(cfg["images"]) != 2 or len(set(labels)) != len(labels):
        raise ValueError("Two examples and unique candidate labels are required")
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")

    def text(x, y, string, size, color=TEXT, bold=True):
        ax.text(x, y, string, fontsize=size, ha="center", va="center",
                color=color, fontweight="bold" if bold else "normal")

    def line(x1, x2, y1, y2):
        ax.plot([x1, x2], [y1, y2], lw=0.65, color="black")

    mid = WIDTH / 2
    text(mid, 6, "Candidate labels for both images", 10)
    text(mid, 18, ", ".join(labels), 10, bold=False)
    for left in PHOTO_LEFT:
        x = left + PHOTO_WIDTH / 2
        line(x, mid, 29, 29)
        ax.annotate("", xy=(x, 37), xytext=(x, 28.5),
                    arrowprops=dict(arrowstyle="-|>", linewidth=0.8,
                                    shrinkA=0, shrinkB=0, color="black", mutation_scale=7))
    line(mid, mid, 24, 29)
    for left, item in zip(PHOTO_LEFT, cfg["images"]):
        text(left + PHOTO_WIDTH / 2, 125, item["title"], 9)
    for left, item in zip(PHOTO_LEFT, cfg["images"]):
        x = left + PHOTO_WIDTH / 2
        relevant = item["relevant"]
        if not set(relevant).issubset(labels):
            raise ValueError("Relevant labels must be candidates")
        noise = [v for v in labels if v not in relevant]
        text(x, 137, "True labels   " + ", ".join(relevant), 8.55, RELEVANT)
        text(x, 147, "Noise labels   " + ", ".join(noise), 8.55, NOISE)

    buf = BytesIO()
    fig.savefig(buf, format="pdf",
                metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)
    with pymupdf.open(stream=buf.getvalue(), filetype="pdf") as doc:
        page = doc[0]
        for left, item in zip(PHOTO_LEFT, cfg["images"]):
            box = pymupdf.Rect(left, PHOTO_TOP, left + PHOTO_WIDTH, PHOTO_BOTTOM)
            source = root / "assets" / item["file"]
            page.insert_image(box, filename=str(source), keep_proportion=True)
        # The source JPEGs stay untouched. Only the embedded copies are downsampled.
        doc.rewrite_images(dpi_threshold=650, dpi_target=548, quality=94)
        doc.set_metadata({"title": "Identical candidate sets with different ground truths",
                          "subject": "CC0 photographs by Rifqi Ramadhan (left) and "
                                     "Ethan Robertson (right). Illustrations only."})
        doc.save(out / "ambiguity.pdf", garbage=4, deflate=True, no_new_id=True)
