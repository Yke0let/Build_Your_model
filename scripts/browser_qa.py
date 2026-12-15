"""Contrôle hors ligne des deux pages locales dans Chromium avec Playwright."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/browser"
CATALOGUE = ROOT / "artifacts/catalogue/index.html"
REPORT = ROOT / "reports/recherche-v2/index.html"
CSV = ("familles.csv", "results.csv", "costs.csv", "experiences.csv")
PNG = ("episodes.png", "familles.png", "calibration.png", "capital.png")


def verify(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp(value):
    return datetime.fromtimestamp(value, UTC).strftime("%Y-%m-%d %H:%M")


def dimensions(page, log):
    log["layout"] = page.evaluate("""() => ({
      viewport: [innerWidth, innerHeight],
      width: document.documentElement.scrollWidth,
      height: document.documentElement.scrollHeight,
      tables: Array.from(document.querySelectorAll('table'), table => {
        const node = table.parentElement;
        const dx = node.scrollWidth - node.clientWidth;
        const dy = node.scrollHeight - node.clientHeight;
        node.scrollBy(dx,dy);
        const values = {rows:table.tBodies[0].rows.length, dx,dy,
          scrollX:node.scrollLeft, scrollY:node.scrollTop};
        node.scrollTo(0,0);
        return values;
      })
    })""")
    layout = log["layout"]
    verify(layout["width"] == layout["viewport"][0], "Débordement horizontal de la page")
    for t in layout["tables"]:
        verify(abs(t["dx"] - t["scrollX"]) <= 1 and abs(t["dy"] - t["scrollY"]) <= 1, "Tableau tronqué")


def snapshot(page, log, name, full=False):
    path = OUT / f"{name}.png"
    page.screenshot(path=path, full_page=full, animations="disabled")
    log["captures"][path.name] = sha(path)


def press(page, selector, mobile):
    element = page.locator(selector)
    if mobile:
        element.tap()
    else:
        element.click()


def check_detail(page, row):
    command = f"python scripts/catalogue.py --episode {row[0]} --view bars"
    verify(page.locator("#detail code").inner_text() == command, "Identifiant de détail erroné")
    verify(page.locator("tr.active button").inner_text() == stamp(row[0]), "Sélection incohérente")
    state = "Fin non confirmée" if row[10] else "Confirmation"
    status = f"Pic {stamp(row[8])} UTC · {state} {stamp(row[9])} UTC"
    verify(page.locator("#detail strong").inner_text() == status, "Dates de résolution incohérentes")
    text = page.locator("#detail div").inner_text()
    verify(
        all(label in text for label in ("−60 min", "−15 min", "−5 min", "juste avant")),
        "Jalons manquants",
    )
    values = [s.split()[-1] for s in text.replace("\u202f", "").replace("\xa0", "").split("/")]
    expected = [float(v) for v in row[11:15]]
    verify(
        len(values) == 4
        and all(
            abs(float(v.replace(",", ".")) - e) <= 0.0051 for v, e in zip(values, expected, strict=True)
        ),
        "Prix antérieurs incohérents",
    )


def check_list(page, expected, index=0):
    count = re.sub(r"\s+", "", page.locator("#count").inner_text())
    pages = max(1, (len(expected) + 24) // 25)
    verify(count == f"{len(expected)}mouvements·page{index + 1}/{pages}", "Compteur incorrect")
    verify(page.locator("#prev").is_disabled() == (index == 0), "État précédent")
    verify(page.locator("#next").is_disabled() == (index + 1 == pages), "État suivant")
    subset = expected[index * 25 : index * 25 + 25]
    verify(
        page.locator("#body button").all_inner_texts() == [stamp(r[0]) for r in subset],
        "Lignes ou ordre incorrects",
    )
    if subset:
        check_detail(page, subset[0])
    else:
        verify("Aucun résultat" in page.locator("#detail").inner_text(), "État vide absent")


def catalogue(page, log, name):
    mobile = name == "mobile"
    # Référence indépendante de la fonction de filtrage et de tri du navigateur.
    payload = CATALOGUE.read_text().split("const rows=", 1)[1].split(",families=", 1)[0]
    rows = sorted(json.loads(payload), key=lambda r: -r[0])
    verify(len(rows) == 46259 and all(r[0] < 1735689600 for r in rows), "Inventaire catalogue incorrect")
    check_list(page, rows)
    snapshot(page, log, f"{name}-catalogue", full=True)
    filtered = rows
    domain = [
        ("start", "2024-01-01", lambda r: r[0] >= 1704067200),
        ("end", "2024-02-01", lambda r: r[0] < 1706745600),
        ("direction", "1", lambda r: r[1] == 1),
        ("family", "impulse", lambda r: r[2] == "impulse"),
        ("amp", "3000", lambda r: r[3] >= 3000),
        ("speed", "50", lambda r: r[4] >= 50),
    ]
    log["filtered_counts"] = {"initial": len(rows)}
    for field, value, predicate in domain:
        control = page.locator(f"#{field}")
        if field in ("direction", "family"):
            control.select_option(value)
        else:
            control.fill(value)
        filtered = list(filter(predicate, filtered))
        check_list(page, filtered)
        log["filtered_counts"][field] = len(filtered)
    for col in (4, 5, 3):
        page.locator("#sort").select_option(str(col))
        filtered.sort(key=lambda r: (-r[col], -r[0]))
        check_list(page, filtered)
    press(page, "#next", mobile)
    check_list(page, filtered, 1)
    press(page, "#body tr:nth-child(3) button", mobile)
    check_detail(page, filtered[27])
    log["episode"] = filtered[27][0]
    snapshot(page, log, f"{name}-detail", full=True)
    press(page, "#prev", mobile)
    check_list(page, filtered)
    page.locator("#amp").fill("99999999")
    check_list(page, [])
    press(page, "button[type=reset]", mobile)
    page.wait_for_selector("#body button")
    check_list(page, rows)
    verify(
        page.locator("#filters").evaluate(
            "f => Array.from(f.elements).every(e=>e.type==='reset'||!e.value||e.id==='sort'&&e.value==='0')"
        ),
        "Réinitialisation incomplète",
    )


def report(page, log, name):
    verify("recherche-v2" in page.locator("header").inner_text(), "Mauvaise campagne")
    verify(
        [t["rows"] for t in log["layout"]["tables"]] == [28, 16, 4, 28, 6, 86],
        "Lignes de rapport absentes",
    )
    verify(page.locator("img").count() == len(PNG), "Nombre de figures")
    log["images"] = {}
    for pos, filename in enumerate(PNG):
        img = page.locator("img").nth(pos)
        meta = img.evaluate("""async img => {
          await img.decode();
          return {alt:img.alt, caption:img.parentElement.querySelector('figcaption').innerText,
            width:img.naturalWidth, height:img.naturalHeight, display:img.clientWidth};
        }""")
        verify(img.is_visible() and all(meta.values()), f"Figure ou légende absente {filename}")
        prefix, raw = img.get_attribute("src").split(",", 1)
        data = base64.b64decode(raw, validate=True)
        verify(
            prefix == "data:image/png;base64" and data == (REPORT.parent / filename).read_bytes(),
            f"PNG incohérent {filename}",
        )
        log["images"][filename] = {**meta, "sha256": hashlib.sha256(data).hexdigest()}
    snapshot(page, log, f"{name}-rapport", full=True)
    verify(page.locator("a").count() == len(CSV), "Liens du rapport")
    log["downloads"] = {}
    for filename in CSV:
        with page.expect_download() as event:
            press(page, f'a[href="{filename}"]', name == "mobile")
        download = event.value
        verify(
            download.suggested_filename == filename and not download.failure(),
            f"Échec du téléchargement {filename}",
        )
        checksum = sha(download.path())
        verify(checksum == sha(REPORT.parent / filename), f"CSV incohérent {filename}")
        log["downloads"][download.url] = checksum


def run_page(context, name, path, fn, log):
    page = context.new_page()
    page.set_default_timeout(8000)
    log.update(
        source_sha256=sha(path),
        captures={},
        requests=[],
        responses=[],
        failed=[],
        console=[],
        errors=[],
        sockets=[],
    )
    page.on("request", lambda req: log["requests"].append(req.url))
    page.on("response", lambda res: log["responses"].append([res.url, res.status]))
    page.on("requestfailed", lambda req: log["failed"].append([req.url, req.failure]))
    page.on("websocket", lambda ws: log["sockets"].append(ws.url))
    page.on("console", lambda msg: log["console"].append([msg.type, msg.text]))
    page.on("pageerror", lambda exc: log["errors"].append(str(exc)))
    try:
        page.goto(path.as_uri(), wait_until="load")
        dimensions(page, log)
        fn(page, log, name)
        log["external"] = [url for url in log["requests"] if urlsplit(url).scheme != "file"]
        verify(not log["external"] and not log["sockets"], "Requête externe")
        verify(
            not log["errors"] and not any(kind == "error" for kind, _ in log["console"]),
            "Erreur console ou JavaScript",
        )
        verify(all(status == 200 for _, status in log["responses"]), "Réponse en erreur")
        # Chromium interrompt la navigation quand un lien CSV devient un téléchargement.
        log["unexplained_failures"] = [
            [url, err]
            for url, err in log["failed"]
            if not (url in log.get("downloads", {}) and err == "net::ERR_ABORTED")
        ]
        verify(not log["unexplained_failures"], "Requête échouée")
        verify(sha(path) == log["source_sha256"], "Page modifiée durant le contrôle")
        log["ok"] = True
    except (ValueError, OSError, IndexError, TypeError, PlaywrightError) as exc:
        log.update(ok=False, exception=str(exc))
        if not page.is_closed():
            snapshot(page, log, f"{name}-{fn.__name__}-failure")
    finally:
        page.close()


def main():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".venv-qa/browsers"))
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"playwright": version("playwright"), "offline": True, "checks": {}}
    with sync_playwright() as play, play.chromium.launch(headless=True) as browser:
        result["chromium"] = browser.version
        for name, width, height in (("bureau", 1440, 960), ("mobile", 390, 844)):
            with browser.new_context(
                viewport={"width": width, "height": height},
                is_mobile=name == "mobile",
                has_touch=name == "mobile",
                locale="fr-FR",
                timezone_id="Africa/Johannesburg",
                offline=True,
            ) as context:
                for path, fn in ((CATALOGUE, catalogue), (REPORT, report)):
                    key = f"{name}-{fn.__name__}"
                    log = result["checks"][key] = {}
                    run_page(context, name, path, fn, log)
                    print(key, log.get("exception", "OK"), flush=True)
    result["ok"] = all(r["ok"] for r in result["checks"].values())
    (OUT / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
