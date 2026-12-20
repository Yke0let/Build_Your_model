"""Recette Chromium hors ligne. Ouvrir les pages V4 via file:// dans deux fenêtres isolées."""

import json
import os
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(os.environ["V4WEB"])
OUT = Path(os.environ["V4"]) / "atlas"
LOG = OUT / "browser.json"
checks = []


def check(page, label):
    page.locator("main:not([aria-busy=true])").wait_for(timeout=18000)
    assert "Lecture interrompue" not in page.inner_text("main"), page.inner_text("main")[:400]
    assert page.evaluate("document.body.scrollWidth<=innerWidth+2"), label
    checks.append(label)


def recipe(browser, mobile):
    screen = "mobile" if mobile else "desktop"
    view = {"width": 390, "height": 834} if mobile else {"width": 1440, "height": 980}
    c = browser.new_context(
        offline=True, viewport=view, is_mobile=mobile, has_touch=mobile, accept_downloads=True
    )
    p = c.new_page()
    p.set_default_timeout(6500)
    errors = []
    requests = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on("request", lambda req: requests.append(req.url))

    def validate(case):
        check(p, screen + " · " + case)
        assert not errors, errors

    def click(selector):
        a = p.locator(selector).first
        a.click()
        validate(selector)

    def cmd(key, arg=""):
        click(f'[data-do="{key}"]' + (f'[data-v="{arg}"]' if arg else ""))

    def change(key, value):
        p.select_option("#" + key, str(value))
        validate(key + "=" + str(value))

    def image(k):
        p.screenshot(path=OUT / (screen + "-" + k + ".png"))

    def notes():
        p.fill("#idea", '=2+4, "Éviter le piège" <script>')
        cmd("save")
        for kind in ("json", "csv"):
            with p.expect_download() as dl:
                cmd("export", kind)
            body = dl.value.path().read_text()
            assert "Éviter le piège" in body
            if kind == "csv":
                assert "'=2" in body
            else:
                assert json.loads(body)[-1]["revele"] == (not p.url.endswith("aveugle.html"))

    p.goto((ROOT / "aveugle.html").as_uri())
    validate("aveugle")
    image("aveugle")
    p.keyboard.press("ArrowRight")
    validate("pas au clavier")
    assert p.evaluate("S.step") == 1
    cmd("fresh")
    cmd("play")
    assert p.evaluate("S.playing")
    cmd("play")
    assert not p.evaluate("S.playing")
    change("unit", "M1")
    change("upper", "W1")
    cmd("zoom", "1")
    cmd("pan", "1")
    assert p.evaluate("S.offset") > 0
    cmd("pan", "0")
    cmd("candle")
    p.keyboard.press("Escape")
    notes()
    assert not any("assets/" in u and "assets/blind/" not in u for u in requests)
    assert p.evaluate("Array.from(cache.keys()).every(k=>k.startsWith('b-'))")
    cmd("reveal")
    assert "Depuis la décision initiale" in p.inner_text("main")
    cmd("stop")
    change("run", "wide")
    assert p.evaluate("!S.revealed")
    p.goto((ROOT / "index.html").as_uri())
    validate("visite")
    assert p.evaluate("document.querySelectorAll('.plot').length")
    image("visite")
    cmd("example")
    cmd("page", "cover")
    change("year", 2023)
    change("side", -1)
    cmd("mov")
    assert "Mouvement" in p.inner_text("h1")
    cmd("page", "families")
    change("method", "pilot")
    image("familles")
    cmd("pairExample")
    p.locator('[data-do="one"]').first.focus()
    p.keyboard.press("Enter")
    validate("première paire au clavier")
    assert p.evaluate("S.page==='one'")
    cmd("revealPair", "B")
    assert p.evaluate("S.revealB&&!S.revealA")
    cmd("revealPair", "A")
    assert p.evaluate("S.revealB&&S.revealA")
    cmd("stop")
    change("pair", "match_t")
    assert p.evaluate("!S.revealB&&!S.revealA")
    image("lecture")
    cmd("page", "veto")
    change("v3", "refused")
    change("scope", "all")
    change("v3", "all")
    change("result", "reversal")
    p.fill("#query", "absent")
    cmd("search")
    assert "Aucune observation" in p.inner_text("main")
    cmd("clear")
    cmd("page", "families")
    for m in (
        "simple_H4_20",
        "deep_fusion_42",
        "matrix_H4_5",
        "hdbscan_H4_5",
        "dtw_H4_5",
        "shape_up_H4_10",
    ):
        change("method", m)
    cmd("family")
    cmd("page", "models")
    change("block", 28)
    change("methodYear", 2024)
    change("run", "wide")
    cmd("page", "proof")
    cmd("page", "book")
    notes()
    assert p.locator("main script").count() == 0
    assert all(u.startswith(("file:", "blob:", "data:")) for u in requests)
    assert not errors, errors
    c.close()


def main():
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            args=["--disable-background-networking", "--disable-sync", "--disable-component-update"]
        )
        for mobile in [False, True]:
            recipe(browser, mobile)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            test = Path(tmp) / "index.html"
            test.write_text((ROOT / "index.html").read_text())
            p = browser.new_page(offline=True)
            p.goto(test.as_uri())
            p.get_by_text("Lecture interrompue").wait_for()
            p.locator("[data-do=retry]").click()
            p.get_by_text("Lecture interrompue").wait_for()
            checks.append("bloc absent et réessai")
        result = {"passed": True, "version": browser.version, "total": len(checks), "checks": checks}
        browser.close()
        temp = LOG.with_suffix(".tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        temp.replace(LOG)
        print(len(checks), "contrôles réussis")


if __name__ == "__main__":
    main()
