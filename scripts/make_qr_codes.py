"""
Generate print-ready QR codes for ManiTaskGen web links.

Outputs under docs/assets/qr/:
  qr_demo_space.png / .svg — the live Gradio demo (recommended for posters)
  qr_project_page.png      — the GitHub Pages project page
  qr_demo_space_small.png  — small PNG for README embedding

Usage (from the repository root):
    python scripts/make_qr_codes.py
"""

import os

import qrcode
from qrcode.image.svg import SvgPathImage

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "docs", "assets", "qr")

LINKS = {
    "qr_demo_space": "https://maniacwallnut-manitaskgen.hf.space",
    "qr_project_page": "https://manitaskgen.github.io/",
}


def make_png(url: str, path: str, box_size=30):
    qr = qrcode.QRCode(
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=box_size,
        border=4,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(path)
    return img.size


def make_svg(url: str, path: str):
    qr = qrcode.QRCode(
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        border=4,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(image_factory=SvgPathImage)
    img.save(path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, url in LINKS.items():
        size = make_png(url, os.path.join(OUT_DIR, f"{name}.png"))
        make_svg(url, os.path.join(OUT_DIR, f"{name}.svg"))
        print(f"{name}: {url} -> png {size[0]}x{size[1]}, svg")
    # small one for README
    make_png(
        LINKS["qr_demo_space"],
        os.path.join(OUT_DIR, "qr_demo_space_small.png"),
        box_size=6,
    )
    print("qr_demo_space_small.png written")


if __name__ == "__main__":
    main()
