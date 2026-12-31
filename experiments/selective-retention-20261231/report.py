"""Build an offline, time-aligned view from verified records, without new trials."""

import json
from pathlib import Path
from typing import Any

from audit import verify


def cases() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for run in ("run-02", "run-01"):
        directory = Path(__file__).parent / run
        verify(directory / "cases.jsonl")
        raw = (directory / "cases.jsonl").read_text().splitlines()
        grades = (directory / "grades.jsonl").read_text().splitlines()
        for line, score in zip(raw, grades, strict=True):
            row, g = json.loads(line), json.loads(score)
            layout = result.setdefault(str(g["seed"]), {})
            case = layout.setdefault(str(len(g["changed"]) // 2), {"kept": {}})
            name = g["policy"]
            if name == "all":
                e = sorted(row["evidence"], key=lambda a: a["tick"])
                case["values"] = [[x["bearing"], x["distance"]] for x in e]
                case["body"] = g["body"]
                case["changed"] = g["changed"]
                case["after"] = g["follow_up"]
            case["kept"][name] = g["admitted"]
    return result


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Four readings to keep · LOGOS</title>
<style>
*{box-sizing:border-box}body{background:#f5f5ef;color:#1b2c38;margin:0;font:16px/1.5 system-ui,sans-serif}
main{width:min(1180px,95%);margin:36px auto}h1{font-size:clamp(30px,5vw,54px);line-height:1.08;letter-spacing:-.04em;margin:10px 0}
p{margin:8px 0 16px;max-width:82ch}header,small{font:600 12px/1.5 ui-monospace,monospace;letter-spacing:.06em;color:#42625f}
.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:20px 0 15px}
select,button{background:white;border:1px solid #bdc8c6;border-radius:7px;color:inherit;padding:9px 12px;font:inherit;cursor:pointer}
button[aria-pressed=true]{color:white;background:#183e46}button:disabled{opacity:.38;cursor:default}
.panel{padding:18px;background:#fff;border:1px solid #dfe2de;border-radius:14px}
#caption{font-weight:650;margin:0 0 15px}.scroll{overflow:auto}table{width:100%;min-width:845px;border-spacing:4px;table-layout:fixed}
th,td{font-size:14px;text-align:center;padding:7px 0;border-radius:5px;font-variant-numeric:tabular-nums}
th:first-child{text-align:left;width:132px;background:white;position:sticky;left:0}th:last-child{width:88px}
td{background:#edf0ee;color:#667479}td.kept{background:#334960;color:white}
td.delta,.delta{background:#ffdfb9;color:#763807}td.back,.back{background:#bce7dc;color:#124d43}
td.source{background:#f5f5ef;color:#293d4d}td.source span{display:block;color:#5a6974;font-size:12px}
td.delta,td.back{font-weight:700}.legend{display:flex;flex-wrap:wrap;gap:8px;font-size:13px;margin:14px 0 2px}
.legend span{padding:5px 10px;border-radius:5px}.kept{background:#334960;color:#fff}
#detail{margin-top:18px;padding:15px;background:#e8edea;border-radius:8px}footer{font-size:14px;max-width:90ch;margin-top:17px}
@media(max-width:650px){.panel{padding:10px}main{margin:16px auto}.controls{gap:6px}button{padding:7px}}
</style><main>
<header>LOGOS &nbsp; / &nbsp; SOPHIA &nbsp; / &nbsp; 31 DEC 2026</header>
<h1>Four readings to keep</h1>
<p>Each row shows the same twelve observations. With room for four, which rules preserve a brief change and the next return to normal?</p>
<div class="controls"><label>Layout <select id="layout"></select></label>
<button data-k="0">Routine</button><button data-k="1">One interruption</button><button data-k="2">Two interruptions</button></div>
<section class="panel"><div id="caption"></div><div class="scroll"><table aria-label="Retained range readings by time"></table></div>
<div class="legend"><span class="delta">Δ Changed</span><span class="back">↩ First return</span><span class="kept">● Other retained</span><span>— Discarded</span></div>
<div id="detail" aria-live="polite"></div></section>
<footer>Each interruption exchanges the ranges attached to two bearings. A complete follow-up requires both the changed reading and the next ordinary reading at that bearing. The full control stores every sample. The experiment supplied focus and the filters. Sophia retrieved the retained readings. No physical sensors were used.</footer>
</main><script>
const records=DATA_HERE;
const names={recent:"Recent",jump:"Jump",bearing:"Bearing",switch:"Switch",transition:"Transition",all:"Full control"};
const select=document.querySelector("#layout"), buttons=[...document.querySelectorAll("button")];
const seeds=Object.keys(records).sort((a,b)=>b.slice(0,3).localeCompare(a.slice(0,3))||a.localeCompare(b));
for (const seed of seeds) select.add(new Option((seed.startsWith("642")?"Reserve · ":"First · ")+seed, seed));
let phase="1";
function render(){
 const layout=records[select.value]; if(!layout[phase]) phase="1";
 buttons.forEach(b=>{ b.disabled=!layout[b.dataset.k]; b.setAttribute("aria-pressed",b.dataset.k===phase); });
 const c=layout[phase], values=c.values.slice(2), after=Object.values(c.after);
 document.querySelector("#caption").textContent=c.body+" · Initial readings at "+c.values.slice(0,2).map(v=>v[0]+"° = "+v[1]+" mm").join(" and ");
 let table="<tr><th>Capture time</th>"+values.map((v,i)=>"<th>"+(102+i)+"</th>").join("")+"<th>Follow-ups</th></tr>";
 table+="<tr><th>Range (mm)</th>"+values.map(v=>'<td class="source">'+v[1]+"<span>"+v[0]+"°</span></td>").join("")+"<td class='source'>—</td></tr>";
 for(const [key,label] of Object.entries(names)){
  const slots=c.kept[key]; if(!slots) continue;
  const paired=Object.entries(c.after).filter(([t,u])=>slots.includes(+t)&&slots.includes(u)).length;
  table+="<tr><th>"+label+"</th>"+values.map((v,i)=>{
    const t=i+102, hit=slots.includes(t), change=c.changed.includes(t), back=after.includes(t);
    const mark=!hit?"—":change?"Δ":back?"↩":"●";
    const tag=!hit?"":change?"delta":back?"back":"kept";
    return '<td class="'+tag+'" title="'+t+" · "+v[0]+"° · "+v[1]+" mm"+'">'+mark+"</td>";
  }).join("")+"<td>"+(after.length?paired+" / "+after.length:"—")+"</td></tr>";
 }
 document.querySelector("table").innerHTML=table;
 const msg=phase==="0"?"No bearings changed sides. Every bounded rule still discarded eight ordinary readings.":
 (phase==="2"?"Transition favors newer crossings and drops the first interruption. Switch keeps all four changed readings but no evidence of recovery.":
 c.kept.transition?"Transition gives the first return the same priority as the departure. Switch gives priority only to departures.":"Compare the changed readings with the first returns. Transition was designed after these cases.");
 document.querySelector("#detail").textContent=msg+(phase!=="0"&&after.length<c.changed.length?" The final two readings have no later observation.":"");
}
buttons.forEach(b=>b.onclick=()=>{phase=b.dataset.k;render()});select.onchange=render;render();
</script></html>
"""


if __name__ == "__main__":
    print(
        PAGE.replace(
            "DATA_HERE",
            json.dumps(cases(), separators=(",", ":")).replace("<", "\\u003c"),
        ),
        end="",
    )
