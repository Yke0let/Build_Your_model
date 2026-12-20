"""Recette locale de l’index et du lecteur d’origine dans Chromium."""

import csv
import hashlib
import json
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

OUT = Path(os.environ["AUDIT"]) / "exports/browser"
LOTS = Path(os.environ["VISU"]) / "lots"
ORIGINAL = Path("ATELIER_VOL25.html").resolve()
BATCH = LOTS / "lot-001.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def catalog(p, label):
    p.goto((LOTS / "index.html").as_uri())
    assert p.locator("#rows tr").count() == 168
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    p.screenshot(path=OUT / f"index-{label}.png", full_page=True)
    p.click("#forward")
    assert p.locator("#rows tr").count() == 176
    p.locator("#page").fill("322")
    p.press("#page", "Tab")
    assert p.is_disabled("#forward")
    p.locator("#find").fill("sans-cas")
    assert "Aucun" in p.inner_text("#rows")
    p.click("#reset")
    p.select_option("#scenario", "rule_breakout")
    assert "368" in p.inner_text("#result")
    p.click("#reset")
    p.fill("#find", "2024-42-0")
    assert p.locator("#rows tr").count() == 1
    assert "2024-42-0" in p.inner_text("#rows")
    with p.expect_popup() as popup:
        p.locator("#rows a").first.click()
    popup.value.wait_for_url(BATCH.as_uri())
    assert "2024-42-0" in popup.value.locator("body").inner_text()
    popup.value.close()
    p.click("header a[href*='ATELIER']")
    p.wait_for_url(ORIGINAL.as_uri())
    p.click("nav button[data-view=replay]")


def player(p, label):
    p.set_input_files("#importTrace", BATCH)
    expect(p.locator("#importMsg")).to_contain_text("168 ")
    assert p.locator("#caseIndex option").count() == 170 and p.input_value("#caseIndex") == "2"
    assert p.is_hidden("#optLimit")
    assert "fictif" not in p.inner_text("#sourceNote")
    p.click("#nextEvt")
    assert "Alerte" in p.inner_text("#live")
    assert p.input_value("#cursor") == "16"
    assert "Entrée" not in p.inner_text("#eventlog")
    assert "Net" not in p.inner_text("#live")
    before = p.evaluate(
        "()=>['chart','live','eventlog','barText','barTitle','legend','stamp','sourceNote','counter'].map(k=>document.getElementById(k).outerHTML)"
    )
    # Modifier en mémoire tous les prix et contenus futurs, comparer le graphique et les textes visibles.
    after = p.evaluate("""()=>{
     const previous=episodes[caseNo],tmp=structuredClone(previous);
     episodes[caseNo]=tmp;
     for (let j=at+1;j<tmp.bars.length;j++)tmp.bars[j]=[tmp.bars[j][0],1,2,0,1];
     for (const e of tmp.events)if(e.i>at){e.raison='MASQUE';e.prix=123;e.net=456;e.score=.1}
     draw();
     const shown=['chart','live','eventlog','barText','barTitle','legend','stamp','sourceNote','counter'].map(k=>document.getElementById(k).outerHTML);
     episodes[caseNo]=previous;draw();return shown;
    }""")
    assert before == after
    p.click("#forward")
    assert "Entrée" not in p.inner_text("#eventlog")
    p.evaluate("document.activeElement.blur()")
    p.keyboard.press("ArrowRight")
    assert p.input_value("#cursor") == "18" and "Entrée" in p.inner_text("#eventlog")
    p.locator("#chart").scroll_into_view_if_needed()
    p.screenshot(path=OUT / f"entree-{label}.png", full_page=True)
    p.keyboard.press("ArrowLeft")
    assert p.input_value("#cursor") == "17"
    p.click("#play")
    expect(p.locator("#cursor")).not_to_have_value("17")
    p.click("#play")
    assert p.inner_text("#play") == "Lire"
    p.click("#finish")
    assert "2024-42-0" in p.inner_text("#live") and "Net enregistré" in p.inner_text("#live")
    assert "−8100,00" in "".join(p.inner_text("#live").split())
    p.click("#restart")
    assert p.input_value("#cursor") == "0"
    p.select_option("#caseIndex", "17")
    p.click("#finish")
    assert "2024-42-15" in p.inner_text("#live") and "59483,66" in "".join(p.inner_text("#live").split())
    assert "Seuil franchi" in p.inner_text("#eventlog")
    p.screenshot(path=OUT / f"sortie-{label}.png", full_page=True)
    p.select_option("#caseIndex", "90")
    p.click("#finish")
    assert "Abstention" in p.inner_text("#live") and "Net enregistré" not in p.inner_text("#live")
    p.select_option("#caseIndex", "91")
    p.click("#finish")
    assert "2024-137-0" in p.inner_text("#live")
    p.click("#restart")
    p.click("#userAction button:first-child")
    p.fill("#noteTest", "Vérification locale de l’export du carnet")
    p.click("#save")
    with p.expect_download() as exported:
        p.click("#md")
    assert "Import 90" in exported.value.path().read_text()
    exported.value.delete()
    p.click("#returnTo")
    p.set_input_files(
        "#importTrace",
        {
            "name": "invalide.json",
            "mimeType": "application/json",
            "buffer": b'{"version":1,"episodes":[]}',
        },
    )
    expect(p.locator("#importMsg")).to_contain_text("Import refus")
    assert p.input_value("#caseIndex") == "91"
    p.screenshot(path=OUT / f"refus-{label}.png", full_page=True)
    return {
        "lot": digest(BATCH),
        "mutation_futur": before == after,
        "positions": [1, 16, 90],
        "abstention": 89,
        "refus": p.inner_text("#importMsg"),
    }


def bulk(p):
    # Le sélecteur temporaire permet de réutiliser le validateur exact du lecteur sur chaque lot.
    with (LOTS / "lots.csv").open() as f:
        files = list(csv.DictReader(f))
    p.evaluate("""()=>{
       const el=document.createElement('input');el.type='file';el.multiple=true;el.id='bulk';document.body.append(el);
    }""")
    report = []
    for start in range(0, len(files), 10):
        batch = files[start : start + 10]
        p.set_input_files("#bulk", [LOTS / x["fichier"] for x in batch])
        rows = p.evaluate("""async()=>{
          const result=[];
          for (const file of document.querySelector('#bulk').files) {
            if(file.size>16000000)throw Error(file.name);
            const eps=validate(JSON.parse(await file.text()));
            result.push([file.name,file.size,eps.length,eps.reduce((n,x)=>n+x.bars.length,0)]);
          }
          return result;
        }""")
        assert rows == [
            [x["fichier"], int(x["octets"]), int(x["episodes"]), int(x["bougies"])] for x in batch
        ]
        report.extend(rows)
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    initial = digest(ORIGINAL)
    result = {"original": initial}
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            args=["--disable-background-networking", "--disable-dev-shm-usage"], downloads_path=OUT
        )
        result["chromium"] = b.version
        for label, w, h in [("mobile", 390, 844), ("bureau", 1440, 960)]:
            c = b.new_context(
                viewport={"width": w, "height": h},
                is_mobile=label == "mobile",
                has_touch=label == "mobile",
                locale="fr-FR",
                offline=True,
                accept_downloads=True,
            )
            c.tracing.start(screenshots=True, snapshots=True, sources=True)
            p = c.new_page()
            p.set_default_timeout(15000)
            errors = []
            external = []
            p.on(
                "request",
                lambda q, external=external: (
                    external.append(q.url) if not q.url.startswith(("file:", "data:", "blob:")) else None
                ),
            )
            p.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            p.on(
                "console", lambda m, errors=errors: errors.append(m.text) if m.type == "error" else None
            )
            try:
                catalog(p, label)
                result[label] = player(p, label)
            except Exception:
                p.screenshot(path=OUT / f"erreur-{label}.png")
                print(p.url, errors, external)
                raise
            finally:
                c.tracing.stop(path=OUT / f"trace-{label}.zip")
            assert not errors and not external, (errors, external)
            result[label].update(erreurs=errors, externes=external)
            print(label, result[label], flush=True)
            if label == "bureau":
                result["validation"] = bulk(p)
            assert not errors and not external, (errors, external)
            c.close()
        b.close()
    assert digest(ORIGINAL) == initial and len(result["validation"]) == 322
    (OUT / "resultats.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("Lots validés", len(result["validation"]))


if __name__ == "__main__":
    main()
