"""Contrôle en Chromium hors ligne des pages statiques locales."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def verify(profile):
    url = (Path("reports/v2_16000") / profile / "index.html").resolve().as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-dev-shm-usage", "--disable-background-networking"]
        )
        page = browser.new_page()
        page.context.set_offline(True)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "request",
            lambda request: (
                errors.append(request.url) if not request.url.startswith(("file:", "data:")) else None
            ),
        )
        page.goto(url)
        assert not errors, errors
        assert page.locator("#leg option").count() == int(page.locator(".tile b").first.inner_text())
        assert page.locator("#eco tbody tr").count() > 90
        assert page.locator("#detail").inner_text() == ""
        s = page.locator("#status").inner_text()
        page.click("#next")
        assert s != page.locator("#status").inner_text()
        page.click("#reveal")
        assert "ATR" in page.locator("#detail").inner_text()
        print(profile, page.locator("#events").inner_text())
        page.click("#reset")
        assert page.locator("#detail").inner_text() == ""
        page.select_option("#mode", "close")
        assert page.locator("#leg option").count() > 0
        page.fill("#search", "consensus")
        assert page.locator("#pred tbody tr").count() == 2
        page.set_viewport_size({"width": 375, "height": 700})
        assert page.evaluate("document.documentElement.scrollWidth") <= 375
        page.get_by_text("Fiches de motifs", exact=False).click()
        page.wait_for_load_state()
        assert page.url.endswith("families/index.html")
        page.locator("details summary").first.click()
        assert not errors, errors
        page.locator('a[href$=".html"]').first.click()
        page.wait_for_load_state()
        assert page.locator("canvas").count() >= 2
        page.click("#next")
        assert page.input_value("#num") == "2"
        print("Fiche neuronale", page.url.split("/")[-1])
        page.goto(url)
        page.get_by_text("Voisins tabulaires", exact=False).click()
        page.wait_for_load_state()
        page.locator('a[href$=".html"]').first.click()
        page.wait_for_load_state()
        assert page.locator("canvas").count() >= 2
        page.click("#next")
        assert page.input_value("#num") == "2"
        page.check("#reveal")
        print("Fiche tabulaire", page.url.split("/")[-1])
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    verify(sys.argv[1])
