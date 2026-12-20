"""Exécuter avec le Python Playwright local. Contrôle intégral des seuils dans Chromium."""

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path.cwd()
VISU = Path(os.environ["VISU"])
ASSETS = Path(os.environ["AUDIT"]) / "assets"
OUT = ASSETS.parent / "review"
UI = ROOT / "src/vol25/audit/web"

SCAN = r"""async fold=>{
  F=fold; S.key=F.key; G=await get('signals-'+F.key,Int8Array);
  const names=Object.keys(F.th);
  const members=n=>n==='uncalibrated'?[...selectedMembers(n)].sort((a,b)=>{
    const section=k=>['tab','neural','witness'].indexOf(F.sources[k].split('/')[3]);
    return section(a)-section(b)||(a<b?-1:a>b?1:0);
  }):selectedMembers(n);
  const spec=names.map(n=>({name:n,ix:members(n).map(m=>F.raw.indexOf(m)),
    offset:F.signals.indexOf(n)*F.n,th:F.th[n],total:0,changed:0,checked:0,first:-1,high:0,examples:[]}));
  const raw=new Float64Array(2*F.raw.length), cal=new Float64Array(2*F.raw.length);
  if(spec.some(s=>!s.ix.length || s.ix.some(i=>i<0)))throw Error('Membre absent');
  for(let j=0;j<F.n;j+=4096){
    const z=await get('raw-'+F.key+'-'+chunk(j),Float64Array);
    if(z.length!==Math.min(4096,F.n-j)*raw.length)throw Error('Dimension erronée');
    for(let i=j;i<Math.min(F.n,j+4096);i++){
      for(let v=0;v<raw.length;v++){
        const x=clamp(z[(i-j)*raw.length+v],0,1);
        raw[v]=x; cal[v]=transform(x,F.raw[v>>1],v%2);
      }
      for(const s of spec){
        const input=s.name==='uncalibrated'?raw:cal;
        const score=[0,0];
        for(const l of s.ix){
          score[0]+=input[2*l];
          score[1]+=input[2*l+1];
        }
        score[0]/=s.ix.length;
        score[1]/=s.ix.length;
        const actual=G[s.offset+i], computed=decide(score,s.th);
        s.total++;
        if(actual!==computed){
          if(s.first===-1)s.first=i;
          s.changed++;
          s.high=Math.max(s.high,Math.min(Math.abs(score[0]-s.th[0]),Math.abs(score[1]-s.th[1])));
          if(s.examples.length<5)s.examples.push({i,score,actual,computed});
        }
        if(j===i || (actual!==computed && s.changed<=5)){
          S.name=s.name;
          const r=await ratings(i);
          if(r.d!==computed||r.p[0]!==score[0]||r.p[1]!==score[1])throw Error('Écart avec ratings '+s.name+' '+i);
          s.checked++;
        }
      }
    }
  }
  return spec.map(({name,total,changed,first,high,checked,examples})=>({year:F.year,seed:F.seed,method:name,total,changed,first,high,checked,examples}))
}"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    observed = []
    requests = []
    result = []
    with tempfile.TemporaryDirectory(dir=OUT) as work, sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--disable-background-networking", "--disable-dev-shm-usage"])
        page = browser.new_page()
        page.context.set_offline(True)
        page.on("pageerror", lambda e: observed.append(str(e)))
        page.on("request", lambda r: requests.append(r.url))
        source = Path(work) / "check.html"
        source.write_text('<!doctype html><meta charset="utf-8"><base href="' + VISU.as_uri() + '/">')
        page.goto(source.as_uri())
        scripts = {}
        for name in ("reader", "models"):
            f = UI / (name + ".js")
            scripts[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
            page.add_script_tag(url=f.as_uri())
        for y in (2023, 2024):
            for s in (42, 137):
                manifest = json.loads((ASSETS / f"{y}-{s}.json").read_text())
                rows = page.evaluate(SCAN, manifest)
                result += rows
                print(y, s, sum(r["changed"] for r in rows), "écarts JS", flush=True)
        external = [u for u in requests if not u.startswith(ROOT.as_uri() + "/")]
        evidence = {
            "chromium": browser.version,
            "requests": len(requests),
            "external": external,
            "errors": observed,
            "source_sha256": scripts,
            "total": sum(r["total"] for r in result),
            "changed": sum(r["changed"] for r in result),
            "checked": sum(r["checked"] for r in result),
            "examples": [r for r in result if r["changed"]],
        }
        browser.close()
    if observed or external or len(result) != 140 or evidence["total"] != 73660440:
        raise ValueError(evidence)
    (OUT / "reader.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    with (OUT / "reader.csv").open("w") as file:
        w = csv.DictWriter(
            file,
            fieldnames=["year", "seed", "method", "total", "changed", "first", "high", "checked"],
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    main()
