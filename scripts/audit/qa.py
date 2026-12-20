"""Recette de l'index V2.2 par URL file, sans serveur, en profil Chromium vierge."""

import csv
import io
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

A = Path(os.environ["AUDIT"])
H = Path(os.environ["VISU"])
OUT = A / "checks"
SCRIPT = Path("scripts/audit/mutation.js").read_text()
LOG = []


def check(browser, profile, width, height):
    errors = []
    requests = []
    tests = []
    ctx = browser.new_context(
        viewport={"width": width, "height": height}, locale="fr-FR", offline=True, accept_downloads=True
    )
    ctx.tracing.start(screenshots=True, snapshots=False, sources=False)
    page = ctx.new_page()
    page.set_default_timeout(8000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda e: errors.append(e.text[:300]) if e.type == "error" else None)
    page.on("request", lambda r: requests.append(r.url))
    page.on("requestfailed", lambda r: errors.append(r.url + " " + str(r.failure)))
    ev = page.evaluate
    loc = page.locator

    def ready():
        loc("#work:empty").wait_for(state="attached")
        assert ev("document.documentElement.scrollWidth<=innerWidth+1"), ev(
            "[S.page,innerWidth,document.documentElement.scrollWidth]"
        )
        assert not errors, errors

    def log(label):
        ready()
        tests.append(label)
        print(profile, label, flush=True)

    def click(css):
        loc(css).first.click()
        ready()

    def sel(key, value):
        loc("#" + key).select_option(str(value))
        ready()

    def snap(name):
        page.screenshot(path=OUT / f"{profile}-{name}.png")

    def act(k, v=""):
        ev("([o,v])=>action(o,v)", [k, str(v)])
        ready()

    def nav(k):
        click(f'nav [data-v="{k}"]')
        assert ev("S.page") == k

    def dismiss():
        click('#dialog [data-do="close"]')

    def note(seq):
        click("#ideas")
        loc("#obs").fill('Essai local <b>texte</b> "cas"\nà revoir ' + str(seq))
        loc("#experiment").fill("Garder les entrées et comparer deux sorties.")
        loc("#params").fill("Maintien ou suivi")
        click("#noteForm button")
        assert ev("notes.length") == seq
        assert not loc("#notebook b").count()
        click('[data-do="dismiss"]')

    try:
        page.goto((H / "index.html").as_uri())
        loc("article h1").wait_for()
        log("ouverture locale")
        assert ev(
            "Array.from(document.querySelectorAll('nav button')).every(x=>x.scrollWidth<=x.clientWidth+1)"
        )
        snap("journal")
        assert ev(
            "[chosen().length,chosen().filter(x=>x.crossed).length,chosen().filter(x=>x.realized).length]"
        ) == [88, 14, 10]
        sel("group", "common")
        assert ev("chosen().length") == 17 and loc("svg circle").count() == 17
        sel("dir", 1)
        assert ev("chosen().every(x=>x.side===1)")
        click('[data-do="clear"]')
        click('[data-do="matrix"][data-v="1|0"]')
        assert loc("#dialog tbody tr").count() == 4
        dismiss()
        sel("name", "abstain")
        assert ev("!chosen().length") and "Aucun cas" in loc("article").inner_text()
        sel("name", "consensus")
        sel("key", "2024-137")
        assert ev("chosen().length") == 78
        sel("key", "2024-42")
        log("filtres, cellule liée, graines et sélection vide")
        click('svg [data-v="2024-42-15"]')
        assert ev("S.page==='replay'&&S.blind")
        click('[data-do="back"]')
        assert ev("S.page==='journal'&&S.key==='2024-42'")
        click('tr[data-v="2024-42-0"]')
        assert ev("S.blind&&S.i===3636&&signal(S.i)===-1")
        assert (
            "0.59771359" in loc("#details").inner_text() and "437215.15" not in loc("#app").inner_html()
        )
        assert ev(
            "Array.from(document.querySelectorAll('svg [data-v]')).every(b=>+b.dataset.v<=stamp(S.i))"
        )
        snap("aveugle")
        page.keyboard.press("ArrowLeft")
        ready()
        assert ev("S.i===3635")
        page.keyboard.press("ArrowRight")
        ready()
        click('[data-do="zoom"][data-v="0.65"]')
        assert ev("S.zoom<72")
        click('[data-do="start"]')
        assert ev("S.i===0")
        sel("speed", 4)
        click('[data-do="play"]')
        page.wait_for_timeout(690)
        act("play") if ev("!!timer") else None
        assert ev("S.i>0&&!timer")
        page.keyboard.press("d")
        ready()
        assert ev("S.i===S.focus")
        for tf in ["M5", "M15", "H1", "H4", "M1"]:
            click(f'[data-do="quick"][data-v="{tf}"]')
        for tf in ev("units"):
            sel("tf", tf)
            assert loc("svg").count() >= 1
        sel("tf", "H4")
        log("clavier, lecture, pause, début, saut, zoom et 21 unités")
        if profile == "bureau":
            for label, idx in (
                ("perte", 3636),
                ("gain", ev("T.find(x=>x.id==='2024-42-15').decision")),
                ("abstention", 60),
                ("lacune", 226224),
            ):
                ev("i=>openCase('2024-42','consensus',i)", idx)
                result = ev(SCRIPT)
                (OUT / f"mutation-{label}.json").write_text(json.dumps(result, indent=2))
                assert result["equal"] and len(result["before"]) == 9 and result["futureMinutes"] > 0, (
                    result
                )
                log("futur modifié sur copie · " + label)
            act("trade", "2024-42-0")
        click('[data-do="node"][data-v="2"]')
        loc("#feature").fill("partial_H4_body")
        assert loc("#variables tbody tr:visible").count() == 1
        click('[data-do="node"][data-v="3"]')
        sel("metric", "knn")
        click('[data-do="future"]')
        click('[data-do="neighbor"]')
        click('[data-do="node"][data-v="4"]')
        sel("model", "logit")
        sel("hazard", "knn")
        assert ev(
            "async()=>{const value=(await aux(S.i))[84];return Number.isFinite(value)||document.querySelector('#details').innerText.includes('fréquence d’apprentissage')}"
        )
        sel("hazard", "kit_pair")
        click('tr[data-do="horizon"]')
        assert "masqué" in loc("#dialog").inner_text()
        dismiss()
        click('[data-do="node"][data-v="5"]')
        sel("remove", "lightgbm")
        assert "9 autres" in loc("#details").inner_text()
        click("#details summary")
        assert loc("#details .hit").count() > 0
        log("variables, voisins, modèles, risque, ablation et lignes de code")
        note(1)
        assert ev("notes[0].masque&&!notes[0].apres_revelation")
        click('[data-do="reveal"]')
        assert ev("!S.blind&&focusTrade().net===-8100")
        click('[data-do="exit"]')
        assert ev("stamp(S.i)===focusTrade().exit_time")
        note(2)
        click("#ideas")
        assert ev("notes[1].apres_revelation")
        for filetype in ["json", "md", "csv"]:
            with page.expect_download() as info:
                click(f'[data-do="download"][data-v="{filetype}"]')
            path = OUT / f"notes-test-{profile}.{filetype}"
            info.value.save_as(path)
            contents = path.read_text(encoding="utf-8-sig")
            assert "Maintien ou suivi" in contents
            if filetype == "json":
                assert len(json.loads(contents)) == 2
            if filetype == "csv":
                assert len(list(csv.DictReader(io.StringIO(contents)))) == 2
        click('[data-do="copyNotes"]')
        click('[data-do="dismiss"]')
        log("notes avant et après, copie, exports CSV JSON Markdown")
        click('[data-do="comparison"]')
        sel("variant", "fixed_trailing")
        assert loc("article svg").count() == 3
        snap("comparaison")
        sel("group", "unique")
        click('[data-do="anchor"]')
        assert ev("!!S.compare")
        assert loc('[data-do="seedAt"]').count() == 2
        loc('[data-do="seedAt"]').last.click()
        ready()
        assert ev("S.blind && S.page==='replay'")
        act("back")
        if profile == "bureau":
            ev(
                "async()=>{const z=M.review.stale.find(x=>x.name==='entry_H4_1');await openCase(z.year+'-'+z.seed,z.name,z.i)}"
            )
            act("node", 6)
            assert "Origine occupée" in loc("#details").inner_text()
            check_origin = ev(SCRIPT)
            assert check_origin["equal"]
            (OUT / "mutation-origine.json").write_text(json.dumps(check_origin, indent=2))
            act("back")
        log("politiques à entrées constantes et divergences")
        nav("alerts")
        click('[data-do="catalog"][data-v="old"]')
        assert loc("#dialog tbody tr").count() == 69
        dismiss()
        click('[data-do="delay"]')
        dismiss()
        click('[data-do="alertK"][data-v="3"]')
        sel("kind", "miss")
        click('[data-do="alert"]')
        dismiss()
        for id_ in ev("M.analogues.map(z=>z.id)"):
            act("analogue", id_)
            assert loc("#dialog svg").count() == 2
            dismiss()
        sel("year", "2024")
        log("catalogue, alertes, huit analogues et filtres")
        nav("families")
        click('[data-do="family"]')
        assert loc("#dialog svg").count() >= 2
        dismiss()
        nav("factors")
        sel("key", "2024-42")
        sel("name", "rule_breakout")
        act("bin", ev("distribution().findIndex(x=>x.data.length>0)"))
        click('#dialog [data-do="draw"]')
        dismiss()
        click('[data-do="cell"]')
        click('[data-do="trial"]')
        dismiss()
        log("familles, distribution et grille reliées aux simulations")
        nav("models")
        act("method", "consensus|down")
        assert ev(
            "scanState.ids.length===M.perf.find(x=>fold(x)&&x.method==='consensus'&&x.side==='down').alerts"
        )
        dismiss()
        nav("cal")
        sel("name", "consensus")
        click('[data-do="keep"]')
        assert loc("#dialog tbody tr").count() == 573
        dismiss()
        click('tr[data-do="calbin"]')
        assert ev(
            "scanState.ids.length===M.calibration.find(x=>fold(x)&&x.method==='consensus'&&x.side===side(S.dir)).n"
        )
        dismiss()
        snap("calibration")
        nav("risk")
        loc('[data-do="day"]').last.click()
        ready()
        dismiss()
        nav("control")
        click('[data-do="numeric"]')
        dismiss()
        log("classement, calibration, cumul et parité numérique")
        nav("journal")
        click('[data-do="clear"]')
        act("scan", "missed")
        click('#dialog [data-do="minute"]')
        assert ev("S.blind")
        act("demo")
        assert ev("S.i===60&&signal(S.i)===0")
        act("trade", "2024-42-15")
        assert ev("focusTrade().net===59483.66")
        page.reload()
        loc("article h1").wait_for()
        assert ev("notes.length===2")
        log("occasions manquées, trois exemples, persistance locale")
        assert not errors and all(u.startswith("file:") for u in requests), errors
    finally:
        trace = OUT / f"trace-{profile}.zip"
        ctx.tracing.stop(path=trace)
        LOG.append(
            {
                "profile": profile,
                "viewport": [width, height],
                "tests": tests,
                "errors": errors,
                "requests": len(requests),
                "external": [u for u in requests if not u.startswith("file:")],
                "trace": trace.name,
            }
        )
        (OUT / "qa.json").write_text(json.dumps(LOG, indent=2, ensure_ascii=False))
        ctx.close()


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            args=["--disable-background-networking", "--disable-dev-shm-usage"], downloads_path=A / "tmp"
        )
        try:
            check(browser, "bureau", 1440, 930)
            check(browser, "mobile", 390, 844)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
