"""Local labelling page for a session's serves: one clip per serve (from 1.5 s before the
overhead to 3 s after, so SwingVision's speed readout and bounce dot are in it), buttons and
keys for side, first/second serve, serve type, aim (T, body, wide), result and miss direction,
and a notes box. Every change is written straight into
the serves CSV. Runs on this machine only (the footage is the player's own).

Usage: uv run python scripts/label_serves.py data/sessions/swingvision/serves_kaelyn_day2.csv \
    "data/sessions/swingvision/Screen Recording 2026-10-18 at 3.59.02 PM.mov"
A second session needs its own clips folder and port: --clips DIR --port 8766.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import av

LABELS = ("side", "first_second", "serve_type", "aim", "in_out", "miss", "notes")
BEFORE_S, AFTER_S, WIDTH = 1.5, 3.0, 1280


def cut_clip(video: Path, start_s: float, end_s: float, out: Path) -> None:
    """Re-encode [start_s, end_s] of the video as H.264 MP4, WIDTH px wide, no audio."""
    with av.open(str(video)) as src, av.open(str(out), "w") as dst:
        vin = src.streams.video[0]
        rate = vin.average_rate
        vout = dst.add_stream("libx264", rate=rate)
        vout.width = WIDTH
        vout.height = round(vin.height * WIDTH / vin.width / 2) * 2
        vout.pix_fmt = "yuv420p"
        src.seek(int(max(0.0, start_s - 1.0) / vin.time_base), stream=vin)
        n = 0
        for frame in src.decode(vin):
            t = float(frame.pts * vin.time_base)
            if t < start_s:
                continue
            if t > end_s:
                break
            small = frame.reformat(width=vout.width, height=vout.height, format="yuv420p")
            small.pts, small.time_base = n, 1 / rate
            n += 1
            dst.mux(vout.encode(small))
        dst.mux(vout.encode())


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Label serves</title><style>
body{font:15px system-ui;margin:0;background:#111;color:#eee;display:flex;height:100vh}
#list{width:170px;overflow:auto;border-right:1px solid #333}
#list div{padding:8px 12px;cursor:pointer;border-bottom:1px solid #222}
#list div.cur{background:#2a4a7a} #list .done{color:#7c7}
#main{flex:1;display:flex;flex-direction:column;padding:12px;gap:10px;min-width:0}
video{width:100%;max-height:68vh;background:#000}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button{font:inherit;padding:6px 14px;border-radius:6px;border:1px solid #555;background:#222;
 color:#eee;cursor:pointer}
button.on{background:#2a7a4a;border-color:#3c3}
input{font:inherit;flex:1;padding:6px;background:#222;color:#eee;border:1px solid #555;
 border-radius:6px}
.k{color:#888;font-size:12px} #saved{color:#7c7;font-size:13px}
</style></head><body><div id="list"></div><div id="main">
<div class="row"><b id="title"></b><span id="sv"></span><span id="saved"></span></div>
<video id="v" controls loop muted playsinline></video>
<div class="row">Speed: <button data-r="0.25">0.25x</button><button data-r="0.5">0.5x</button>
<button data-r="1">1x</button><span class="k">space play/pause, , . step a frame</span></div>
<div class="row">Side: <button data-f="side" data-v="deuce">Deuce (d)</button>
<button data-f="side" data-v="ad">Ad (a)</button></div>
<div class="row">Serve: <button data-f="first_second" data-v="1">First (1)</button>
<button data-f="first_second" data-v="2">Second (2)</button></div>
<div class="row">Type: <button data-f="serve_type" data-v="flat">Flat (f)</button>
<button data-f="serve_type" data-v="slice">Slice (s)</button>
<button data-f="serve_type" data-v="kick">Kick (c)</button></div>
<div class="row">Aimed at: <button data-f="aim" data-v="t">T (t)</button>
<button data-f="aim" data-v="body">Body (b)</button>
<button data-f="aim" data-v="wide">Wide (w)</button></div>
<div class="row">Result: <button data-f="in_out" data-v="in">In (i)</button>
<button data-f="in_out" data-v="out">Out (o)</button>
<button data-f="in_out" data-v="net">Net (n)</button>
<button data-f="in_out" data-v="let">Let (l)</button></div>
<div class="row">If out, missed: <button data-f="miss" data-v="long">Long (g)</button>
<button data-f="miss" data-v="wide">Wide (e)</button>
<button data-f="miss" data-v="long-wide">Long and wide</button></div>
<div class="row">Notes: <input id="notes" placeholder="anything else (Enter to save)"></div>
<div class="k">Up/down or j/k: previous/next serve. Changes save to the CSV straight away.</div>
</div><script>
let rows=[],cur=0,rate=0.5;const v=document.getElementById('v');
async function load(){rows=await (await fetch('/rows')).json();show(0)}
function done(r){return r.side&&r.first_second&&r.serve_type&&r.aim&&r.in_out&&
 (r.in_out!='out'||r.miss)}
function list(){document.getElementById('list').innerHTML=rows.map((r,i)=>
 `<div class="${i==cur?'cur':''} ${done(r)?'done':''}" onclick="show(${i})">Serve ${r.serve}
 ${done(r)?'&#10003;':''}<br><span class="k">${r.swingvision_type}
 ${r.swingvision_speed_mph} mph</span></div>`).join('')}
function show(i){cur=Math.max(0,Math.min(rows.length-1,i));const r=rows[cur];
 v.src='/clips/serve'+r.serve+'.mp4';v.playbackRate=rate;v.play();
 document.getElementById('title').textContent='Serve '+r.serve;
 document.getElementById('sv').textContent=
  'SwingVision: '+r.swingvision_type+' '+r.swingvision_speed_mph+' mph';
 document.getElementById('notes').value=r.notes||'';paint();list()}
function paint(){document.querySelectorAll('[data-f]').forEach(b=>
 b.classList.toggle('on',rows[cur][b.dataset.f]==b.dataset.v))}
async function save(f,val){rows[cur][f]=val;paint();list();
 const body=JSON.stringify({serve:rows[cur].serve,field:f,value:val});
 const s=await fetch('/save',{method:'POST',body});
 document.getElementById('saved').textContent=s.ok?'saved':'NOT saved';
 setTimeout(()=>document.getElementById('saved').textContent='',1200)}
document.querySelectorAll('[data-f]').forEach(b=>b.onclick=()=>save(b.dataset.f,
 rows[cur][b.dataset.f]==b.dataset.v?'':b.dataset.v));
document.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{rate=+b.dataset.r;v.playbackRate=rate});
const n=document.getElementById('notes');n.onchange=()=>save('notes',n.value);
n.onkeydown=e=>{if(e.key=='Enter')n.blur()};
document.onkeydown=e=>{if(e.target==n)return;const k=e.key;
 const keys={i:['in_out','in'],o:['in_out','out'],n:['in_out','net'],l:['in_out','let'],
  d:['side','deuce'],a:['side','ad'],f:['serve_type','flat'],s:['serve_type','slice'],
  c:['serve_type','kick'],t:['aim','t'],b:['aim','body'],w:['aim','wide'],
  g:['miss','long'],e:['miss','wide']};
 if(keys[k])save(...keys[k]);
 else if(k=='1'||k=='2')save('first_second',k);
 else if(k=='ArrowDown'||k=='j')show(cur+1);else if(k=='ArrowUp'||k=='k')show(cur-1);
 else if(k==' '){v.paused?v.play():v.pause()}
 else if(k==','){v.pause();v.currentTime-=1/30}else if(k=='.'){v.pause();v.currentTime+=1/30}
 else return;e.preventDefault()};
load();
</script></body></html>"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--clips", type=Path, help="clip folder; default label_clips/ beside the CSV")
    a = p.parse_args()
    lock = threading.Lock()

    def read() -> list[dict]:
        rows = list(csv.DictReader(a.csv.open()))
        for r in rows:
            for f in LABELS:
                r.setdefault(f, "")
        return rows

    clips = a.clips or a.csv.parent / "label_clips"
    clips.mkdir(exist_ok=True)
    for r in read():
        out = clips / f"serve{r['serve']}.mp4"
        if not out.exists():
            s, e = float(r["overhead_start_s"]), float(r["overhead_end_s"])
            print(f"cutting serve {r['serve']}")
            try:
                cut_clip(a.video, s - BEFORE_S, e + AFTER_S, out)
            except Exception:
                out.unlink(missing_ok=True)
                raise

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, body: bytes, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _clip(self) -> None:
            """Serve /clips/serveN.mp4 from label_clips/ (file name only), with the byte-range
            requests browsers use for video."""
            f = clips / Path(self.path).name
            if not f.is_file():
                self.send_error(404)
                return
            data = f.read_bytes()
            first, last = 0, len(data) - 1
            rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if rng and (rng[1] or rng[2]):
                if rng[1]:
                    first, last = int(rng[1]), int(rng[2]) if rng[2] else last
                else:  # suffix range: the last N bytes
                    first = max(0, len(data) - int(rng[2]))
                last = min(last, len(data) - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(last - first + 1))
            self.end_headers()
            self.wfile.write(data[first : last + 1])

        def do_GET(self) -> None:
            try:
                if self.path == "/":
                    self._send(PAGE.encode(), "text/html")
                elif self.path == "/rows":
                    with lock:
                        rows = read()
                    self._send(json.dumps(rows).encode(), "application/json")
                elif self.path.startswith("/clips/"):
                    self._clip()
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser dropped a video request it no longer needs

        def do_POST(self) -> None:
            msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/save" or msg["field"] not in LABELS:
                self.send_error(400)
                return
            with lock:
                rows = read()
                for r in rows:
                    if r["serve"] == str(msg["serve"]):
                        r[msg["field"]] = str(msg["value"])
                tmp = a.csv.with_suffix(".tmp")  # write then swap, so a crash never truncates
                with tmp.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                tmp.replace(a.csv)
            self._send(b"ok", "text/plain")

    url = f"http://127.0.0.1:{a.port}/"
    print(f"labelling page: {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
