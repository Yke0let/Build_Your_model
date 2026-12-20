"""Scénarios interactifs dans Chromium local et hors ligne. Aucune dépendance au réseau."""

import csv
import json
import os
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(os.environ["V3"]) / "studio"
WEB = Path(os.environ["V3WEB"])
URI = (WEB / "index.html").as_uri()
LOG = OUT / "browser.json"
errors = []
loads = []
checks = []


def ok(name):
    print("✓", name, flush=True)
    checks.append(name)


def push():
    dst = LOG.with_suffix(".tmp")
    dst.write_text(
        json.dumps(
            {
                "valid": not errors and len(checks) >= 10,
                "checks": checks,
                "errors": errors,
                "requests": len(loads),
                "external": [s for s in loads if not s.startswith("file:")],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    dst.replace(LOG)


def page_for(browser, mobile=False):
    p = browser.new_page(
        locale="fr-FR", viewport={"width": 390 if mobile else 1450, "height": 850}, accept_downloads=True
    )
    p.context.set_offline(True)
    p.set_default_timeout(15000)
    p.on("request", lambda r: loads.append(r.url))
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on("console", lambda e: errors.append(e.text) if e.type == "error" else None)
    return p


def wait(p, expression, arg=None):
    # Polling depuis Playwright. La CSP du rapport interdit eval() dans la page.
    for _ in range(200):
        if p.evaluate(expression, arg):
            return
        if errors:
            break
        p.wait_for_timeout(40)
    raise AssertionError((expression, errors))


def ready(p, selector):
    p.wait_for_selector(selector)
    assert not errors, errors
    assert not p.locator("#status").inner_text()
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), p.url


def button(p, name, v=None):
    sel = f'[data-do="{name}"]'
    if v is not None:
        sel += f'[data-v="{v}"]'
    p.locator(sel).first.click()


def operation(p, action, value=""):
    p.evaluate("async ([op,v])=>{await run(op,v)}", [action, str(value)])
    assert not errors, errors
    assert not p.locator("#status").inner_text()


def blind(browser, mobile):
    start = len(loads)
    p = page_for(browser, mobile)
    p.goto(URI + "#blind")
    ready(p, "#reason")
    now = p.evaluate("S.t")
    assert p.evaluate("typeof M==='undefined' && typeof B==='undefined' && typeof guide==='undefined'")
    assert p.evaluate("Object.values(P.bars).every(a=>a.filter((_,i)=>i%5===0).every(t=>t<=S.t))")
    displayed = p.locator("html").inner_text()
    assert not any(
        k in displayed
        for k in [
            "Repère graphique",
            "Comparaison",
            "24 janvier",
            "Matrice",
            "16 000",
            "P hausse",
            "Renforts",
        ]
    )
    assert p.locator("#goto,.matrix,[data-do=case],.strip,[data-do=prev],#nav nav").count() == 0
    assert p.evaluate(
        "![...document.querySelectorAll('title, text, [title], [aria-label]')].map(e=>e.textContent+' '+e.title+' '+e.getAttribute('aria-label')).join(' ').match(/20\\d\\d-\\d\\d-\\d\\d \\d\\d:\\d\\d/g)?.some(s=>Date.parse(s.replace(' ','T')+'Z')>S.t*1000)"
    )
    p.screenshot(path=OUT / ("mobile.png" if mobile else "blind.png"))
    p.select_option("#tf", "M15")
    wait(p, "document.querySelector('.chart-title')?.innerText.includes('M15')")
    p.locator("svg [data-do=candle]").last.press("Enter")
    ready(p, "dialog[open]")
    p.keyboard.press("Escape")
    button(p, "inside")
    wait(p, "document.querySelector('#tf')?.value==='M1'")
    p.select_option("#choice", index=1)
    p.fill("#reason", "Expérience de test en aveugle")
    p.fill("#hesitation", "Une autre action envisagée")
    button(p, "lock")
    ready(p, "[data-do=finish]")
    entry = p.evaluate("readLocal('actions',[])[0]")
    assert entry["eligible"] and not entry["revealed"]
    assert "M15" in entry["observed"]["bars"] and len(entry["observed"]["views"]) >= 3
    button(p, "nextBlind")
    wait(p, "S.t>" + str(now))
    ready(p, "#reason")
    assert p.evaluate("S.t") == now + 14400
    subset = [Path(u.split("#")[0]).name for u in loads[start:]]
    assert len([s for s in subset if re.fullmatch(r"w\d+_\d\.js", s)]) == 2
    assert not [
        s
        for s in subset
        if not re.fullmatch(
            r"(index\.html|style\.css|(?:primitives|replay|explain|main|compare|notebook|w\d+_\d)\.js)",
            s,
        )
    ], subset
    ok("Aveugle, clavier et préfixes · " + ("mobile" if mobile else "ordinateur"))
    if mobile:
        button(p, "reveal")
        ready(p, "#scope")
        assert p.evaluate("readLocal('actions',[]).every(x=>x.revealed&&!x.eligible)")
        operation(p, "prev")
        assert p.evaluate("readLocal('actions',[]).every(x=>!x.eligible)")
        operation(p, "page", "compare")
        ready(p, ".matrix")
        p.screenshot(path=OUT / "matrix-mobile.png")
        ok("Révélation, retour arrière et matrice mobile")
    else:
        button(p, "lock")
        assert p.evaluate("readLocal('actions',[]).length===1")
    p.close()


def guide_and_replay(p):
    p.goto(URI)
    ready(p, ".strip")
    with (Path(os.environ["V3"]) / "data/marks.csv").open() as f:
        marks = list(csv.DictReader(f))
    for m in marks:
        operation(p, "mark", m["id"])
        assert p.evaluate("S.t") == int(m["closed"])
        operation(p, "at", "pointed")
        assert p.evaluate("S.t") == int(m["pointed"])
        operation(p, "at", "closed")
    operation(p, "mark", "A1")
    assert "27,5" in p.locator("main").inner_text()
    p.screenshot(path=OUT / "guide.png")
    p.fill("#reason", "Aucun signal vendeur")
    p.select_option("#choice", "WAIT")
    button(p, "lock")
    ready(p, "[data-do=reveal]")
    assert not p.evaluate("readLocal('actions',[])[0].eligible")
    ok("Trois vidéos, 13 repères aux deux horloges")
    button(p, "reveal")
    ready(p, "#scope")
    assert p.evaluate("S.scope==='pilot' && S.t===1703865600")
    assert "Votre choix verrouillé" in p.locator("main").inner_text()
    p.screenshot(path=OUT / "history.png")
    for name in ["B6", "BC1", "CD1", "D1"]:
        operation(p, "case", name)
        ready(p, "[data-do=imposed]")
        button(p, "imposed")
        ready(p, "dialog[open]")
        assert "Intervention manuelle" in p.locator("dialog").inner_text()
        button(p, "close")
    ok("États imposés séparés et raccourcis 24, 27, 29 et 4")
    operation(p, "case", "B6")
    for unit in p.evaluate("units"):
        operation(p, "tf", unit)
        if unit != "MN" or p.locator(".chart-title").count():
            assert p.evaluate("S.tf") == unit
    operation(p, "tf", "H4")
    operation(p, "pin", "1706097600,51435591")
    operation(p, "pin", "1706112000,51512676")
    assert "770,85" in p.locator("main").inner_text()
    operation(p, "clear")
    operation(p, "inside")
    p.select_option("#step", "60")
    wait(p, "S.step===60")
    operation(p, "step", 1)
    assert "H4 partielle" in p.locator("main").inner_text()
    operation(p, "play")
    wait(p, "S.t>1706112060")
    operation(p, "play")
    assert not p.evaluate("playing")
    operation(p, "tf", "H4")
    ok("21 échelles, règle, H4 partielle, lecture et pause")


def analyse(p):
    operation(p, "case", "B6")
    p.select_option("#scope", "main")
    wait(p, "document.querySelector('#scope').value==='main' && B.decisions.length>5000")
    operation(p, "page", "models")
    ready(p, "#near")
    assert p.locator("[data-do=rank]").count() > 1
    assert p.locator("[data-do=pattern]").count() > 1
    button(p, "pattern")
    ready(p, "dialog[open]")
    button(p, "close")
    operation(p, "rank", 2)
    p.select_option("#near", "siamese_neighbors")
    wait(
        p, "S.near==='siamese_neighbors' && document.querySelector('#near').value==='siamese_neighbors'"
    )
    operation(p, "method", "multi_partial")
    p.screenshot(path=OUT / "models.png")
    ok("Prédictions, ablations, motifs, DTW et siamois")
    operation(p, "page", "events")
    for k in ["wait", "loss", "badadd", "missed", "reverse"]:
        p.select_option("#kind", k)
        wait(p, f"S.kind==='{k}'")
        assert p.locator("main table").first.locator("tbody tr").count()
        assert k != "badadd" or p.evaluate("B.lines.some(x=>x.action.startsWith('ADD')&&x.net<0)")
    button(p, "line")
    ready(p, "dialog[open]")
    assert "Excursion" in p.locator("dialog").inner_text()
    button(p, "close")
    operation(p, "page", "switches")
    ready(p, "#filter")
    p.select_option("#filter", "REVERSE")
    wait(p, "S.filter==='REVERSE'")
    assert "Nouvelle décision" in p.locator("main").inner_text()
    p.screenshot(path=OUT / "transitions.png")
    ok("Échecs, abstentions, renforcements nuisibles et inversions observées")
    operation(p, "page", "compare")
    ready(p, ".matrix")
    operation(p, "pair", "SI")
    operation(p, "pair", "FM")
    assert p.evaluate("S.left==='SI'&&S.right==='FM'")
    operation(p, "selectTime", p.evaluate("M.tables.mainablations.find(x=>x.policy==='FM').t"))
    button(p, "omit")
    ready(p, "dialog[open]")
    assert "Sans, règles rejouées" in p.locator("dialog").inner_text()
    button(p, "close")
    p.screenshot(path=OUT / "matrix.png")
    with (WEB / "comparaisons/contrastes.csv").open() as f:
        contrasts = [
            x
            for x in csv.DictReader(f)
            if x["sample"] == "all" and x["block"] == "56" and x["family"] == "primary"
        ]
    assert len(contrasts) == 3
    for x in contrasts:
        val = p.evaluate("x=>fmt(x,6)", float(x["effect"]))
        assert val in p.locator("main").inner_text()
    for v in ["reduce-FI", "delay-FI", "trailing-FI"]:
        p.select_option("#alt", v)
        wait(
            p,
            "!!document.querySelector('main .hint') && document.querySelector('main').innerText.includes('Comparaison exploratoire FI')",
        )
        wait(p, "v=>S.alt===v", arg=v)
    ok("Comparateur, retrait d’ajout, réduction, attente et trois contrastes exportés")
    operation(p, "page", "learning")
    ready(p, "#seq")
    assert p.locator("#seq option").count() > 3
    ok("Gestion séquentielle")


def notebook(p):
    operation(p, "page", "book")
    p.fill("#idea", "Exemple de test <img src=x> & essai")
    button(p, "idea")
    wait(p, "readLocal('ideas',[]).length===1")
    exports = {}
    for ext in ["json", "csv", "md"]:
        with p.expect_download() as d:
            button(p, "export", ext)
        exports[ext] = d.value.path().read_text()
        assert "Exemple de test" in exports[ext]
    p.evaluate("localStorage.removeItem(storage+'ideas')")
    p.set_input_files(
        "#import",
        {"name": "test.json", "mimeType": "application/json", "buffer": exports["json"].encode()},
    )
    wait(p, "readLocal('ideas',[]).length===1")
    assert p.evaluate("readLocal('ideas',[])[0].imported && readLocal('ideas',[])[0].exploratory")
    assert not p.locator("img").count()
    ok("Carnet, verrouillage, JSON aller-retour, CSV et Markdown")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                args=["--disable-background-networking", "--disable-dev-shm-usage"]
            )
            blind(browser, False)
            blind(browser, True)
            page = page_for(browser)
            guide_and_replay(page)
            analyse(page)
            notebook(page)
            assert not errors, errors
            assert all(u.startswith("file:") for u in loads)
            ok("Aucune requête externe, aucune erreur de console")
            browser.close()
    except Exception as exc:
        errors.append(str(exc))
        raise
    finally:
        push()
