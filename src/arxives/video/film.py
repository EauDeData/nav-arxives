"""Renders a film: a page that can be drawn at any moment, one picture after the other, to mp4.

    arxives-film film_data/film.json --out film.mp4
    arxives-film film_data/film.json --out frames/ --at 3,10,30     only some moments, as JPEG

Needs playwright with its Chromium (``playwright install chromium``) and imageio-ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

PAGE = Path(__file__).parent / "static" / "film.html"
SIZE = dict(width=1920, height=1080)


class Film:
    """The page of one film in a browser without a network.  Use it in a ``with`` block."""

    def __init__(self, data_file: str | Path):
        self.file = Path(data_file).resolve()

    def __enter__(self) -> "Film":
        from playwright.sync_api import sync_playwright

        self.playwright = sync_playwright().start()
        self.browser = self.playwright.chromium.launch(args=["--allow-file-access-from-files"])
        context = self.browser.new_context(viewport=SIZE, offline=True)
        self.page, self.errors = context.new_page(), []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.goto(PAGE.as_uri())
        data = json.loads(self.file.read_text(encoding="utf-8"))
        folder = self.file.parent.as_uri() + "/"
        self.seconds = self.page.evaluate("([data, folder]) => build(data, folder)",
                                          [data, folder])
        self.page.evaluate("() => Promise.all([...document.images].map((i) => i.decode()))")
        return self

    def __exit__(self, *_) -> None:
        self.browser.close()
        self.playwright.stop()

    def draw(self, seconds: float) -> str:
        """Draws a moment.  Equal answers mean equal pictures."""
        found = self.page.evaluate("(t) => render(t)", seconds)
        if self.errors:
            raise RuntimeError(self.errors[0])
        return found

    def picture(self) -> bytes:
        return self.page.screenshot(type="jpeg", quality=93)

    def write(self, target: str | Path, rate: int = 25) -> None:
        import imageio_ffmpeg

        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe",
            "-c:v", "mjpeg", "-r", str(rate), "-i", "-", "-c:v", "libx264", "-threads", "2",
            "-crf", "19", "-pix_fmt", "yuv420p", "-color_range", "tv", "-vf",
            "scale=in_range=full:out_range=tv", "-movflags", "+faststart", str(target)]
        before = picture = None
        with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
            for i in range(int(self.seconds * rate)):
                look = self.draw(i / rate)
                if look != before:
                    before, picture = look, self.picture()
                writer.stdin.write(picture)
            writer.stdin.close()
        if writer.returncode:
            raise RuntimeError("ffmpeg could not write the film")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data", help="file written by arxives-film-data")
    parser.add_argument("--out", required=True, help="mp4 file, or a folder with --at")
    parser.add_argument("--at", help="only these moments, in seconds: 3,10,30")
    parser.add_argument("--rate", type=int, default=25)
    args = parser.parse_args()
    with Film(args.data) as film:
        if args.at:
            folder = Path(args.out)
            folder.mkdir(parents=True, exist_ok=True)
            for moment in map(float, args.at.split(",")):
                film.draw(moment)
                (folder / f"{moment:06.1f}.jpg").write_bytes(film.picture())
        else:
            film.write(args.out, args.rate)
        print(f"{film.seconds:.1f} seconds ->", args.out)


if __name__ == "__main__":
    main()
