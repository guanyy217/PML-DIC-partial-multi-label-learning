"""Rebuild all three PML-DIC figures, with no training or network access."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output folder")
    parser.add_argument("--check", action="store_true",
                        help="After drawing, compare with the stored numerical references")
    parser.add_argument("--font", choices=["STIXGeneral", "Times New Roman"],
                        default="STIXGeneral", help="STIXGeneral ships with Matplotlib")
    args = parser.parse_args()
    output = args.out.resolve()
    if output == ROOT or any(output.is_relative_to(ROOT / sub) for sub in ("data", "assets")):
        parser.error("Choose an output directory separate from the source data and scripts")
    output.mkdir(parents=True, exist_ok=True)
    # Configure the cache before any plotting-related import, even in a read-only checkout.
    with TemporaryDirectory(dir=output, prefix=".mpl-") as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib as mpl
        mpl.use("Agg")
        mpl.rcdefaults()
        from matplotlib.font_manager import FontProperties, findfont
        from matplotlib.ft2font import FT2Font
        import pymupdf
        from summarize import ranking, validation, compare
        import example
        import nemenyi
        import parameters

        for weight in ["normal", "bold"]:
            prop = FontProperties(family=args.font, weight=weight)
            font = FT2Font(findfont(prop, fallback_to_default=False))
            if not font.get_char_index(ord("³")):
                raise ValueError("Font does not support PML³ER")
        mpl.rcParams.update({"font.family": args.font, "pdf.fonttype": 42,
                             "ps.fonttype": 42, "axes.unicode_minus": False,
                             "text.usetex": False})
        avg, stats = ranking(ROOT / "data", output)
        profiles = validation(ROOT / "data", output)
        example.draw(ROOT, output)
        nemenyi.draw(stats, output)
        with mpl.rc_context({"font.size": 6.8}):
            parameters.draw(profiles, output)
        results = {"font": args.font, "figures": {}, "numeric_check": None}
        for name in ("ambiguity", "Nemenyi", "parameters"):
            with pymupdf.open(output / (name + ".pdf")) as doc:
                page = doc[0]
                image = page.get_pixmap(dpi=432, alpha=False)
                image.save(str(output / (name + ".png")))
                results["figures"][name] = {
                    "page_pt": [round(v, 3) for v in (page.rect.width, page.rect.height)],
                    "png_px": [image.width, image.height],
                }
        if args.check:
            results["numeric_check"] = compare(ROOT / "data", avg, stats, profiles)
        (output / "report.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Created 3 PDF/PNG pairs, {len(stats)} ranks and {len(profiles)} profile points.")
        if args.check:
            print("All computed scores, ranks, statistics and curve points match the references.")


if __name__ == "__main__":
    main()
