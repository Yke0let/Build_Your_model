import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

a = Path(os.environ["V3"]) / "pilot"
with sync_playwright() as pw:
    browser = pw.chromium.launch(args=["--disable-dev-shm-usage", "--disable-background-networking"])
    page = browser.new_page(locale="fr-FR")
    page.context.set_offline(True)
    loads = []
    errors = []
    page.on("request", lambda r: loads.append(r.url))
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto((Path(os.environ["V3WEB"]) / "pilote.html").as_uri())
    for i, t in enumerate(["2023-12-29 16:00", "2024-01-24 16:00"]):
        if i:
            page.click("nav button:last-child")
        page.get_by_text(t + " UTC", exact=True).wait_for()
        assert not any(x.endswith(f"/r{i}.js") for x in loads)
        assert page.locator("svg rect").count() > 10
        page.screenshot(path=a / f"masked-{i}.png")
        page.click("article button")
        page.wait_for_selector("section svg")
        page.screenshot(path=a / f"after-{i}.png", full_page=True)
    assert not errors and all(x.startswith("file:") for x in loads)
    (a / "first_browser.json").write_text(
        json.dumps({"files": [Path(s).name for s in loads], "errors": errors, "valid": True})
    )
    browser.close()
