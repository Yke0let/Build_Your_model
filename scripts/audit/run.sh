#!/usr/bin/env bash
# Exécution à la racine. Relancer la même commande pour reprendre.
set -eo pipefail
test -f PROMPT_CODEX_AUDIT_VISUEL.md
source scripts/audit/env.sh
set -u
exec 9>"$AUDIT/run.lock"
flock -n 9 || { printf '%s\n' "Une reprise V2.2 est déjà active."; exit 2; }
exec > >(tee -a "$AUDIT/logs/reprise.log") 2>&1
step() {
    printf '%s\t%s\n' "$(date -u --iso-8601=seconds)" "$*" | tee -a "$AUDIT/logs/etapes.tsv"
    "$@"
}
step sha256sum --quiet --check docs/audit_attribution/PROTOCOLE.sha256
step sha256sum --quiet --check docs/v2_16000/LIVRAISON.sha256
step python scripts/audit/inputs.py
step python -m vol25.audit.vertical
step .venv-qa/bin/python scripts/audit/vertical.py
for lot in accounts triggers factors calibration assets links review review_stale review_windows exports; do
    step python -m "vol25.audit.$lot"
done
step python scripts/audit/support.py
step .venv-qa/bin/python src/vol25/audit/review_reader.py
step python -m vol25.audit.publish
step .venv-qa/bin/python scripts/audit/exports_browser.py
step .venv-qa/bin/python scripts/audit/qa.py | tee "$AUDIT/logs/qa.log"
step python -m pytest -q -p no:cacheprovider --tb=short tests/audit | tee "$AUDIT/logs/tests.log"
step ruff check src/vol25/audit scripts/audit tests/audit
step python scripts/audit/seal.py
step sha256sum --quiet --check "$AUDIT/LIVRAISON.sha256"
printf '%s\n' "Recette terminée. Ouvrir $VISU/index.html"
