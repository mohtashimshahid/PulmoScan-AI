"""Take README screenshots of the running demo (dev tool; needs `pip install playwright`).

  python app.py                                   # in one terminal
  python -m src.ui.screenshots                    # in another -> docs/screenshots/*.png

Uses the Microsoft Edge (or Chrome) already installed on the machine, so no browser download.
"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def wait_ready(page):
    page.wait_for_selector(".ps-prob", timeout=60_000)  # first sample analysed
    page.wait_for_timeout(1500)  # images and fonts ("networkidle" never fires: Gradio keeps a live connection)


def open_tab(page, name):
    page.get_by_role("tab", name=name).click()
    page.wait_for_timeout(900)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860/?__theme=light")
    ap.add_argument("--out", default="docs/screenshots")
    ap.add_argument("--channel", default="msedge", help="msedge or chrome")
    ap.add_argument("--sample", type=int, default=2, help="gallery thumbnail to click for the Analyze shot")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)

        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.goto(args.url)
        wait_ready(page)
        page.locator("#ps-gallery button").nth(args.sample).click()
        page.wait_for_timeout(2500)
        page.screenshot(path=out / "analyze.png", full_page=True)
        for tab, name in [("Model performance", "performance"), ("How it works", "how-it-works"),
                          ("About", "about")]:
            open_tab(page, tab)
            page.screenshot(path=out / f"{name}.png", full_page=True)

        phone = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                                 is_mobile=True, has_touch=True)
        phone.goto(args.url)
        wait_ready(phone)
        phone.screenshot(path=out / "mobile.png", full_page=False)
        browser.close()
    print(f"saved screenshots to {out}/")


if __name__ == "__main__":
    main()
