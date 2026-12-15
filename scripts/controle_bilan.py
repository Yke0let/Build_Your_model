"""Contrôle du rapport interactif local, dans l’environnement facultatif Playwright."""

import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def run():
    out = Path("artifacts/browser")
    out.mkdir(exist_ok=True, parents=True)
    source = Path("reports/annuel-v1/index.html").resolve()
    results = {"source": hashlib.sha256(source.read_bytes()).hexdigest()}
    with sync_playwright() as driver:
        browser = driver.chromium.launch(args=["--disable-dev-shm-usage"])
        for width, height in [(1440, 960), (390, 844)]:
            page = browser.new_page(
                viewport={"width": width, "height": height}, offline=True, locale="fr-FR"
            )
            issues = []
            page.on("pageerror", lambda err, issues=issues: issues.append(str(err)))
            page.on(
                "console",
                lambda msg, issues=issues: issues.append(msg.text) if msg.type == "error" else None,
            )
            page.on(
                "request",
                lambda req, issues=issues: (
                    issues.append(req.url) if req.url.startswith("http") else None
                ),
            )
            page.goto(source.as_uri())
            assert page.locator("#rows tr").count() == 312
            assert page.locator("#chart path").count() == 2
            assert page.locator("#model option").count() == 78
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.screenshot(path=out / f"annuel-{width}.png", full_page=True)
            page.select_option("#group", label="Ablation")
            assert page.locator("#rows tr").count() == 80
            page.fill("#search", "cross_no_H4")
            assert page.locator("#rows tr").count() == 4
            page.select_option("#sort", "net")
            page.locator("#rows button").first.click()
            assert page.locator("#model").input_value() == "cross_no_H4"
            page.select_option("#year", "2023")
            page.select_option("#seed", "42")
            assert "46,85" in page.locator("#values").inner_text()
            page.select_option("#model", "frequency")
            assert not page.locator("#chart path[d*='NaN']").count()
            page.fill("#search", "inconnu")
            assert not page.locator("#rows tr").count()
            assert not issues, issues
            results[str(width)] = {
                "models": 78,
                "rows": 312,
                "errors": issues,
                "chromium": browser.version,
            }
            page.close()
        browser.close()
    (out / "annuel.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    run()
