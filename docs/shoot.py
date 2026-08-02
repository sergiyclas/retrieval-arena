"""Screenshot the terminal captures and assemble the demo GIF.

Run after `make bench && make report && python docs/make_demo.py`.
Requires playwright and ffmpeg on PATH.
"""

from __future__ import annotations

import http.server
import shutil
import socketserver
import subprocess
import sys
import threading
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
PORT = 8391

CAPTURES = ["01-run-terminal", "02-results-table"]
CHARTS = {
    "03-headline": "results/charts/headline.png",
    "04-per-query": "results/charts/per-query-scifact.png",
    "05-significance": "results/charts/significance-scifact.png",
}


def serve() -> socketserver.TCPServer:
    handler = lambda *args, **kwargs: http.server.SimpleHTTPRequestHandler(  # noqa: E731
        *args, directory=str(ROOT), **kwargs
    )
    httpd = socketserver.TCPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def shoot() -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_context(viewport={"width": 1000, "height": 800}).new_page()
        for name in CAPTURES:
            page.goto(f"http://127.0.0.1:{PORT}/docs/{name}.html")
            page.wait_for_timeout(600)
            page.locator(".term").screenshot(path=str(DOCS / f"{name}.png"))
            print("shot:", name)
        browser.close()


def copy_charts() -> None:
    for target, source in CHARTS.items():
        path = ROOT / source
        if path.exists():
            shutil.copy(path, DOCS / f"{target}.png")
            print("copied:", target)


def build_gif() -> None:
    """Stitch the captures into a slideshow GIF, three seconds per frame."""
    frames = [DOCS / f"{name}.png" for name in [*CAPTURES, *CHARTS]]
    frames = [frame for frame in frames if frame.exists()]
    if not frames or not shutil.which("ffmpeg"):
        print("Skipping GIF: no frames or ffmpeg unavailable")
        return

    listing = DOCS / "frames.txt"
    listing.write_text(
        "".join(f"file '{frame.name}'\nduration 3\n" for frame in frames)
        + f"file '{frames[-1].name}'\n",
        encoding="utf-8",
    )

    palette = DOCS / "palette.png"
    scale = "scale=760:-1:flags=lanczos,pad=ceil(iw/2)*2:ceil(ih/2)*2:(ow-iw)/2:(oh-ih)/2:0x0d1117"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-vf", f"{scale},palettegen=max_colors=96", str(palette)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-i", str(palette),
         "-lavfi", f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5",
         str(DOCS / "demo.gif")],
        check=True,
    )
    palette.unlink(missing_ok=True)
    listing.unlink(missing_ok=True)
    print("built demo.gif")


def main() -> None:
    httpd = serve()
    try:
        shoot()
    finally:
        httpd.shutdown()
    copy_charts()
    build_gif()


if __name__ == "__main__":
    sys.exit(main())
