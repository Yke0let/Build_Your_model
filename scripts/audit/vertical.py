import os
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(args=["--disable-background-networking", "--disable-dev-shm-usage"])
    p = b.new_page()
    p.context.set_offline(True)
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.goto((Path(os.environ["VISU"]) / "verticale.html").as_uri())
    assert not p.locator("#after").is_visible()
    assert "0.597713594" in p.locator("#reason").inner_text() and p.locator("#before rect").count() > 30
    p.click("button")
    assert (
        "437215.15" in p.locator("#after").inner_text() and "−8 100" in p.locator("#after").inner_text()
    )
    p.click("summary")
    assert "net_cents" in p.locator("details").inner_text()
    assert not errors, errors
    p.screenshot(path=os.environ["AUDIT"] + "/checks/verticale.png")
    print("OK 2024-42-0", p.locator("#after").inner_text())
    b.close()
