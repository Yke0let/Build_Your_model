"""Recette indépendante de confidentialité du rejeu local en Chromium hors ligne."""

import base64
import gzip
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

W = Path(os.environ["V4WEB"])
START = (W / "aveugle.html").as_uri()
ASSETS = (W / "assets").as_uri() + "/"
BLIND = ASSETS + "blind/"


def packet(run, index, step):
    key = f"b-{run}-{index}-{step}"
    payload = (W / "assets/blind" / (key + ".js")).read_text().split('"')[3]
    return json.loads(gzip.decompress(base64.b64decode(payload, validate=True)))


def ready(page):
    page.locator('main:not([aria-busy="true"]) h1').wait_for()
    assert "Lecture interrompue" not in page.inner_text("main")


def context(browser, mobile):
    ctx = browser.new_context(
        offline=True,
        is_mobile=mobile,
        has_touch=mobile,
        viewport={"width": 390 if mobile else 1360, "height": 860},
    )
    page = ctx.new_page()
    page.set_default_timeout(14000)
    requests, errors = [], []
    page.on("request", lambda req: requests.append(req.url))
    page.on("pageerror", lambda err: errors.append(str(err)))
    # Simule uniquement le premier choix de l'utilisateur pour rendre les assertions reproductibles.
    page.add_init_script("crypto.getRandomValues=(a)=>{a[0]=0;return a}")
    return ctx, page, requests, errors


def check(page, run, index, step):
    ready(page)
    q = packet(run, index, step)
    source = packet(run, index, 0)
    expected_end = "H4" not in q["bars"]
    state = page.evaluate("([S.run,S.idx,S.step,S.current,S.caseT,S.ended,S.revealed])")
    assert state == [run, index, step, q["t"], source["t"], expected_end, False], state
    body = page.inner_text("main").lower()
    assert not any(
        x in body
        for x in [
            "probabilité",
            "adverse",
            "mfe",
            "mae",
            "gain",
            "calibration",
            "cible",
            "déplacement",
            "succès",
            "échec",
        ]
    )
    assert page.locator("main [data-do=candle]").count() == sum(
        min(20, len(q["bars"].get(k, []))) for k in ["H4", "M5", "D1"]
    )
    assert page.evaluate(
        """() => [...cache.keys()].every(k=>k.startsWith('b-'+S.run+'-'+S.idx+'-') && +k.split('-').at(-1)<=S.step)"""
    )
    assert page.evaluate("""async ()=>{try{await load('labels-'+S.run,'grid');return false}
                              catch(e){return String(e.message).includes('protégé')}}""")
    if not expected_end:
        labels = (
            page.locator("main .plot").first.locator("g").evaluate_all("els=>els.map(x=>x.dataset.v)")
        )
        expected = page.evaluate("a=>a.map(z=>candleLabel(z,'H4'))", q["bars"]["H4"][-20:])
        assert labels == expected
        # L'axe vertical dépend uniquement des vingt H4 du paquet courant.
        expected_svg = page.evaluate(
            """q=>{let d=document.createElement('div');
            d.innerHTML=candles(q.bars.H4.slice(-20),'H4');return d.querySelector('svg').outerHTML}""",
            q,
        )
        assert expected_svg == page.locator("main svg").first.evaluate("el=>el.outerHTML")
    return expected_end


def recipe(browser, mobile):
    ctx, p, requests, errors = context(browser, mobile)
    p.goto(START)
    check(p, "main", 0, 0)
    for step in range(1, 7):
        p.keyboard.press("ArrowRight")
        check(p, "main", 0, step)
    assert requests == [START, *[BLIND + f"b-main-0-{j}.js" for j in range(7)]], requests
    before = len(requests)
    p.select_option("#run", "wide")
    check(p, "wide", 0, 0)
    for step in range(1, 5):
        p.locator("[data-do=next]").click()
        check(p, "wide", 0, step)
    assert p.locator("[data-do=next]").count() == 0
    p.keyboard.press("ArrowRight")
    assert check(p, "wide", 0, 4)
    assert requests[before:] == [BLIND + f"b-wide-0-{j}.js" for j in range(5)]
    p.fill("#idea", "Hypothèse enregistrée avant révélation")
    p.locator("[data-do=save]").click()
    p.locator("[data-do=reveal]").click()
    ready(p)
    assert "Depuis la décision initiale" in p.inner_text("main")
    assert all(
        any(b in url for url in requests)
        for b in ["/grid/labels-wide", "/model/cases-wide-pilot", "/model/hor-wide"]
    )
    p.fill("#idea", "Hypothèse après révélation")
    p.locator("[data-do=save]").click()
    notes = p.evaluate("readLocal('notes',[])")
    assert [n["revele"] for n in notes] == [False, True]
    assert all(n["t"] == packet("wide", 0, 0)["t"] for n in notes)
    before = len(requests)
    p.locator("[data-do=fresh]").click()
    check(p, "wide", 1, 0)
    assert requests[before:] == [BLIND + "b-wide-1-0.js"]
    assert not errors and all(u == START or u.startswith(ASSETS) for u in requests), (errors, requests)
    ctx.close()
    return {
        "blind_before_reveal": 12,
        "steps": 10,
        "gap": 4,
        "notes": len(notes),
        "total_reads": len(requests),
    }


def stale_reply(browser):
    # Inverser artificiellement l'ordre de réponse d'un tirage et du suivant.
    ctx, p, _, errors = context(browser, False)
    p.goto(START)
    ready(p)
    p.evaluate("""() => {const append=document.head.append.bind(document.head);
        document.head.append=(s)=>{if (s.src?.endsWith('b-main-1-0.js')) {
        window.deliver=()=>append(s);return;} append(s)} }""")
    p.locator("[data-do=fresh]").click()
    p.locator("[data-do=fresh]").click()
    assert p.evaluate("S.idx") == 1, "Commande doublée pendant la lecture"
    # Inverser les retours même avec le verrou d'interface, en injectant un second tirage.
    p.evaluate("() => { fresh(); draw() }")
    check(p, "main", 2, 0)
    p.evaluate("window.deliver()")
    p.locator('head script[src*="b-main-1-0"]').wait_for(state="detached")
    check(p, "main", 2, 0)
    assert not errors, errors
    ctx.close()


def slow_first(browser):
    ctx, p, requests, errors = context(browser, False)
    p.add_init_script("""const native=Element.prototype.append;
        Element.prototype.append=function(s){
        if(s.src?.endsWith('b-main-0-0.js')) {window.resume=()=>native.call(this,s);return}
        return native.call(this,s)}""")
    p.goto(START)
    p.keyboard.press("ArrowRight")
    assert p.evaluate("[S.current,S.caseT,S.step]") == [0, 0, 0], "Le rejeu a sauté son point de départ"
    p.evaluate("window.resume()")
    check(p, "main", 0, 0)
    assert not errors and requests == [START, BLIND + "b-main-0-0.js"]
    ctx.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            args=["--disable-background-networking", "--disable-sync", "--disable-component-update"]
        )
        print(browser.version)
        for mobile in (False, True):
            print("mobile" if mobile else "bureau", recipe(browser, mobile), flush=True)
        slow_first(browser)
        stale_reply(browser)
        print("Ancien tirage ignoré.")
        browser.close()
