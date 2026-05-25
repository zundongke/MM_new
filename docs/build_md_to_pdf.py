"""
Render a Markdown file to PDF via markdown → HTML → WeasyPrint.

Run:
    python docs/build_md_to_pdf.py docs/similarity_training_pipeline.md
    # → docs/similarity_training_pipeline.pdf
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import markdown
from weasyprint import HTML, CSS

CSS_TEXT = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "DejaVu Sans", "Helvetica", sans-serif; font-size: 10.5pt;
       line-height: 1.45; color: #222; }
h1   { font-size: 18pt; margin: 0 0 0.4em 0; color: #1b2631; border-bottom: 1px solid #5d6d7e; padding-bottom: 0.2em; }
h2   { font-size: 13pt; margin-top: 1.0em; color: #1b2631; }
h3   { font-size: 11pt; margin-top: 0.8em; color: #34495e; }
p    { margin: 0.45em 0; }
em   { color: #555; }
hr   { border: none; border-top: 1px solid #d5dbdb; margin: 1em 0; }
code { font-family: "DejaVu Sans Mono", "Menlo", monospace; font-size: 9pt;
       background: #f4f6f7; border-radius: 3px; padding: 1px 3px; }
pre  { background: #f4f6f7; border: 1px solid #d5dbdb; border-radius: 4px;
       padding: 8px 10px; font-size: 8.8pt; line-height: 1.35; overflow-x: hidden; }
pre code { background: transparent; padding: 0; }
table { border-collapse: collapse; width: 100%; font-size: 9.5pt; margin: 0.4em 0; }
th, td { border: 1px solid #c5cdd6; padding: 4px 7px; vertical-align: top; }
th { background: #ecf0f1; text-align: left; }
ul, ol { margin: 0.3em 0 0.5em 1.4em; padding: 0; }
li { margin: 0.15em 0; }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("md_path")
    ap.add_argument("--out", default=None, help="output PDF (default: same path with .pdf)")
    args = ap.parse_args()

    md_path = Path(args.md_path).resolve()
    out_path = Path(args.out) if args.out else md_path.with_suffix(".pdf")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    md_text = md_path.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    html_doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'></head><body>{html_body}</body></html>"

    HTML(string=html_doc, base_url=str(md_path.parent)).write_pdf(
        str(out_path), stylesheets=[CSS(string=CSS_TEXT)]
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
