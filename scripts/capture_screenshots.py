"""Capture portfolio screenshots from a running dashboard.

Start the app first, then capture the three views at 2x resolution:

    uv run streamlit run app.py
    uv run python scripts/capture_screenshots.py

Playwright uses the locally installed Microsoft Edge by default so no browser
download is needed; pass ``--channel chrome`` or ``--channel chromium`` to use
another one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

HIDE_CHROME = """
#MainMenu, header[data-testid="stHeader"], footer,
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], .stAppDeployButton,
[data-testid="stAppDeployButton"] { display: none !important; }
"""


def capture(url: str, outdir: Path, channel: str) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    shots = [
        ("Priority list", "dashboard-priority.png"),
        ("Asset detail", "dashboard-asset.png"),
    ]

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel)
        context = browser.new_context(
            viewport={"width": 1440, "height": 950},
            device_scale_factor=2,
            locale="en-US",
        )
        page = context.new_page()
        page.goto(url, wait_until="load", timeout=120_000)
        page.locator("h1").first.wait_for(timeout=120_000)
        page.add_style_tag(content=HIDE_CHROME)
        page.wait_for_timeout(2500)

        written: list[Path] = []
        for tab, filename in shots:
            page.get_by_role("tab", name=tab).click()
            page.wait_for_timeout(3000)
            target = outdir / filename
            page.screenshot(path=str(target), full_page=True)
            written.append(target)

        # Second asset view, scrolled to the sensor-degradation charts.
        page.get_by_text("Deterioration history", exact=True).scroll_into_view_if_needed()
        page.wait_for_timeout(1500)
        target = outdir / "dashboard-degradation.png"
        page.screenshot(path=str(target), full_page=True)
        written.append(target)

        page.get_by_role("tab", name="Fleet view").click()
        page.wait_for_timeout(3000)
        target = outdir / "dashboard-fleet.png"
        page.screenshot(path=str(target), full_page=True)
        written.append(target)

        browser.close()

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--outdir", type=Path, default=Path("docs/img"))
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()

    for path in capture(args.url, args.outdir, args.channel):
        print(f"{path}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
