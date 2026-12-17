"""The tuning window of calibrate_grip.py: the cloth fold's settings as number boxes, written into
config/games/cloth_folding.yaml (only the changed values' lines; every comment and every other line stays as it is).

calibrate_grip.py opens it in a process of its own: a page in the browser, served from this computer only
(http://127.0.0.1:8765, nothing leaves the machine). Change a value (type it, or the arrows), then
    Save                  the changed values into the file (the fold loop reads the file again before every fold)
    Save + fold again     the same, then the next fold starts (as Enter in the terminal does)
    Undo all              every value back to what it was when the window opened (and saved)
    Stop the folds        ends the fold loop (as q + Enter)
A value shown in orange is changed and not saved yet. A value outside its limits (given here) is saved as the limit.

The window and the fold loop talk through two small files in outputs/cloth_folding/ (tune_again.flag, tune_stop.flag):
fast_fold._wait_enter looks for them while it waits for Enter.

This module imports nothing of the game (it must start quickly, without the camera or the arms' libraries).
"""
import re
import sys
from pathlib import Path

import yaml

GAME = Path(__file__).resolve().parents[3]                       # Game_02_Round_02
CONFIG = GAME / "config" / "games" / "cloth_folding.yaml"
FLAGS = GAME / "outputs" / "cloth_folding"
AGAIN, STOP = FLAGS / "tune_again.flag", FLAGS / "tune_stop.flag"

# (section title, [(path in the file, what it is, step, lowest, highest)]). A path's last part may be a list index.
PARAMETERS = [
    ("SPEED", [
        ("fast_fold.duration", "first fold: the swing's time [s] (larger = slower)", 0.1, 1.5, 6.0),
        ("fast_fold.duration_by_arm.follower_blue", "... blue's own swing time [s]", 0.1, 1.5, 6.0),
        ("fast_fold.quarter.speed", "second fold: up and over to the far edge [deg/s]", 5.0, 10.0, 90.0),
        ("fast_fold.motion.travel_speed", "moves with nothing in hand [deg/s]", 5.0, 15.0, 110.0),
        ("fast_fold.motion.home_speed", "back home [deg/s]", 10.0, 20.0, 200.0),
        ("fast_fold.motion.drag_speed", "pulling a cloth over the table [deg/s]", 5.0, 10.0, 75.0),
    ]),
    ("THE PULL BACK before the first fold", [
        ("fast_fold.pull_outward", "pink: pulled this far outwards too (to its left) [m]", 0.01, 0.0, 0.08),
        ("fast_fold.pull_outward_by_arm.follower_blue", "blue: outwards (to its right) [m]; over 0 its fold may be refused",
         0.01, 0.0, 0.08),
        ("fast_fold.pull_near_edge", "its near edge ends this far inside the tape's near edge [m]", 0.01, 0.0, 0.20),
        ("fast_fold.pull_back_lead", "outer cloth, 2nd move: pressed this far in from its near edge [m] (0.15 = middle)",
         0.01, 0.04, 0.15),
        ("fast_fold.pull_near_edge_by_arm.follower_blue", "... blue's own value [m]", 0.01, 0.0, 0.20),
    ]),
    ("FIRST FOLD: the MIDDLE point of the swing (measured from the far corner on the other side)", [
        ("fast_fold.mid.down", "back towards the arms [m]", 0.01, 0.0, 0.20),
        ("fast_fold.mid.across", "along the far edge, towards the arm's side [m]", 0.01, 0.0, 0.20),
        ("fast_fold.mid.up", "height over the table [m]", 0.01, 0.04, 0.20),
    ]),
    ("FIRST FOLD: the END point (where the corner is put down)", [
        ("fast_fold.end_past", "further out past the far corner [m] (+ further, - shorter)", 0.005, -0.05, 0.05),
        ("fast_fold.end_drop", "comes straight down from this high over the end [m]", 0.01, 0.0, 0.20),
        ("fast_fold.end_above", "stops this high over the cloth, then opens [m]", 0.005, 0.0, 0.05),
    ]),
    ("SECOND FOLD: the top and the END point", [
        ("fold2.lift_height", "the edge lifted straight up to this high [m]", 0.01, 0.08, 0.25),
        ("fold.place_back", "put down this far short of the far edge [m]", 0.005, 0.0, 0.10),
    ]),
]
# Everything else (the grip, the touch, where cloths are pulled to and parked, ...) is in the file itself, each
# value explained there: config/games/cloth_folding.yaml.


# ---------------------------------------------------------------------------------------------- the file
def split_path(path):
    return [int(p) if p.isdigit() else p for p in path.split(".")]


def get(data, path):
    """The value at a path ("a.b.0") in the loaded file; KeyError when it is not there."""
    value = data
    for part in split_path(path):
        try:
            value = value[part]
        except (KeyError, IndexError, TypeError) as error:
            raise KeyError(path) from error
    return value


def number_text(value, step):
    """A number as the file writes it: as many decimals as the step has, at least one, no needless zeros."""
    decimals = max(1, len(f"{step:.6f}".rstrip("0").split(".")[1]))
    text = f"{float(value):.{decimals}f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


KEY_LINE = re.compile(r"^(\s*)([A-Za-z_][\w]*)\s*:(.*)$")


def find_line(lines, keys):
    """The index of the line holding the key path `keys` (names only), by the file's indentation."""
    start, end, indent = 0, len(lines), -1
    for depth, key in enumerate(keys):
        found = None
        child_indent = None
        for i in range(start, end):
            m = KEY_LINE.match(lines[i])
            if not m or lines[i].lstrip().startswith("#"):
                continue
            this = len(m.group(1))
            if this <= indent:
                break                                    # left the parent's block
            if child_indent is None:
                child_indent = this                      # the block's own indentation: its first key's
            if this == child_indent and m.group(2) == key:
                found = i
                break
        if found is None:
            raise KeyError(".".join(keys[:depth + 1]))
        indent = len(KEY_LINE.match(lines[found]).group(1))
        start = found + 1
        end = len(lines)
        last = found
    return last


def set_values(text, changes):
    """The file's text with {path: (value, step)} put in: only those lines change (the value, the comment kept where
    it stands). Raises ValueError when the result would not read back as exactly the old file with those values."""
    lines = text.split("\n")
    before = yaml.safe_load(text)
    want = yaml.safe_load(text)
    for path, (value, step) in changes.items():
        parts = split_path(path)
        names = [p for p in parts if isinstance(p, str)]
        index = [p for p in parts if isinstance(p, int)]
        i = find_line(lines, names)
        m = KEY_LINE.match(lines[i])
        rest = m.group(3)
        hash_at = rest.find("#")
        old_value, comment = (rest, "") if hash_at < 0 else (rest[:hash_at], rest[hash_at:])
        if index:                                        # a number inside a list written on the one line
            current = yaml.safe_load(old_value)
            target = current
            for k in index[:-1]:
                target = target[k]
            target[index[-1]] = float(number_text(value, step))
            new_value = yaml.safe_dump(current, default_flow_style=True, width=10 ** 6).strip()
        else:
            new_value = number_text(value, step)
        head = f"{m.group(1)}{m.group(2)}: {new_value}"
        if comment:                                      # the comment stays in its column where the value allows
            column = len(m.group(1)) + len(m.group(2)) + 1 + hash_at
            head = head.ljust(column - 1) + " " if len(head) < column else head + "  "
        lines[i] = head + comment
        holder = want
        for part in parts[:-1]:
            holder = holder[part]
        holder[parts[-1]] = float(number_text(value, step))
    new_text = "\n".join(lines)
    if yaml.safe_load(new_text) != want:
        raise ValueError("the changed file would not read back as meant: nothing written")
    del before
    return new_text


def save(changes, path=CONFIG):
    """Write {path: (value, step)} into the config file (the file as it was before this session's first save is kept
    beside it as cloth_folding.yaml.before_tuning)."""
    text = path.read_text(encoding="utf-8")
    new_text = set_values(text, changes)
    backup = path.with_name(path.name + ".before_tuning")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------- the two flags
def clear_flags():
    for flag in (AGAIN, STOP):
        try:
            flag.unlink()
        except OSError:
            pass


def take_flag():
    """"again" / "stop" when the window asked for it since the last call (the flag is taken away), else None."""
    for name, flag in (("stop", STOP), ("again", AGAIN)):
        if flag.exists():
            clear_flags()
            return name
    return None


def raise_flag(flag):
    FLAGS.mkdir(parents=True, exist_ok=True)
    flag.write_text("1")


# ---------------------------------------------------------------------------------------------- the window
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>cloth fold tuning</title><style>
body{font:14px system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 16px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
header b{margin-right:12px} button{font:inherit;padding:6px 14px;border:1px solid #888;border-radius:6px;background:#fff;cursor:pointer}
button.go{background:#1f6f3f;color:#fff;border-color:#1f6f3f} button.stop{background:#a22;color:#fff;border-color:#a22;margin-left:auto}
#status{width:100%;color:#444;min-height:1.2em} main{max-width:900px;margin:0 auto;padding:8px 16px 40px}
h2{font-size:14px;margin:18px 0 6px} .row{display:flex;align-items:center;gap:10px;padding:3px 0;border-bottom:1px solid #e4e4e0}
.row label{flex:1} .row input{width:90px;font:inherit;text-align:right;padding:3px 6px;border:1px solid #999;border-radius:4px}
.row input.changed{background:#ffe2b8;border-color:#d07000} .row input.bad{background:#ffd0d0;border-color:#c00}
.row small{width:250px;color:#777;font-size:12px}
</style></head><body><header><b>Cloth fold tuning</b>
<button id="save">Save</button><button id="again" class="go">Save + fold again</button><button id="undo">Undo all</button>
<button id="stop" class="stop">Stop the folds</button><div id="status">change a value, then Save (the next fold reads the file again)</div></header>
<main id="main"></main><script>
let saved = {};
const status = t => document.getElementById('status').textContent = t;
function mark(i){const v=parseFloat(i.value);i.className=isNaN(v)?'bad':(Math.abs(v-saved[i.dataset.path])>1e-9?'changed':'')}
async function load(){
  const r = await (await fetch('/values')).json(); const m = document.getElementById('main'); m.innerHTML=''; saved={};
  for (const sec of r){ const h=document.createElement('h2'); h.textContent=sec.title; m.appendChild(h);
    for (const p of sec.parameters){ saved[p.path]=p.value; const d=document.createElement('div'); d.className='row';
      d.innerHTML='<label></label><input type="number"><small></small>';
      d.children[0].textContent=p.what; const i=d.children[1]; i.value=p.text; i.step=p.step; i.min=p.low; i.max=p.high;
      i.dataset.path=p.path; i.oninput=()=>mark(i); d.children[2].textContent=p.low+' .. '+p.high+'   '+p.path; m.appendChild(d);}}
}
async function post(url, body){const r=await fetch(url,{method:'POST',body:JSON.stringify(body||{})});return await r.json()}
async function save(){
  const values={}; for (const i of document.querySelectorAll('input')){const v=parseFloat(i.value);
    if(isNaN(v)){status('not a number: '+i.dataset.path);return false} values[i.dataset.path]=v}
  const r=await post('/save',values); status(r.message); if(r.ok) await load(); return r.ok}
document.getElementById('save').onclick=save;
document.getElementById('again').onclick=async()=>{if(await save()){const r=await post('/again');status(document.getElementById('status').textContent+'   |   '+r.message)}};
document.getElementById('undo').onclick=async()=>{const r=await post('/undo');status(r.message);await load()};
document.getElementById('stop').onclick=async()=>{const r=await post('/stop');status(r.message)};
load();
</script></body></html>"""


class Panel:
    """What the window shows and does (the browser page asks it through the small server below)."""

    def __init__(self, path=CONFIG):
        self.path = path
        self.first = self.values()                       # the values when the window opened (Undo all)

    def table(self):
        data = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        out = []
        for title, parameters in PARAMETERS:
            rows = []
            for path, what, step, low, high in parameters:
                try:
                    value = float(get(data, path))
                except (KeyError, TypeError, ValueError):
                    continue                             # not in this file: no box for it
                rows.append({"path": path, "what": what, "step": step, "low": low, "high": high,
                             "value": float(number_text(value, step)), "text": number_text(value, step)})
            if rows:
                out.append({"title": title, "parameters": rows})
        return out

    def values(self):
        return {row["path"]: row["value"] for section in self.table() for row in section["parameters"]}

    def save(self, values):
        """Write the values that differ from the file's (each kept within its limits). (ok, what was done)."""
        limits = {p[0]: p[2:] for _, ps in PARAMETERS for p in ps}
        now, changes = self.values(), {}
        for path, value in values.items():
            if path not in now:
                continue
            step, low, high = limits[path]
            value = float(number_text(min(max(float(value), low), high), step))
            if value != now[path]:
                changes[path] = (value, step)
        if not changes:
            return True, "nothing changed"
        try:
            save(changes, self.path)
        except (OSError, ValueError, KeyError) as error:
            return False, f"NOT saved: {error}"
        return True, "saved: " + ", ".join(f"{p.split('.', 1)[-1]} = {number_text(v, s)}" for p, (v, s) in changes.items())


def serve(panel, port=8765, open_browser=True):
    """The window: a page on this computer only (http://127.0.0.1:<port>), opened in the browser."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):                   # nothing into the fold loop's terminal
            pass

        def reply(self, body, kind="application/json"):
            raw = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/values":
                self.reply(panel.table())
            else:
                self.reply(PAGE, "text/html")

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                body = {}
            if self.path == "/save":
                ok, message = panel.save(body)
            elif self.path == "/undo":
                ok, message = panel.save(panel.first)
                message = "every value back to what it was when this window opened" if ok else message
            elif self.path == "/again":
                raise_flag(AGAIN)
                ok, message = True, "folding again ..."
            elif self.path == "/stop":
                raise_flag(STOP)
                ok, message = True, "the fold loop is told to stop"
            else:
                ok, message = False, "?"
            self.reply({"ok": ok, "message": message})

    server = None
    for p in range(port, port + 20):                     # the next free port from 8765
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            break
        except OSError:
            continue
    if server is None:
        print("(no tuning window: no free port; edit config/games/cloth_folding.yaml by hand instead)")
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"TUNING WINDOW: {url}  (opens in the browser; it writes config/games/cloth_folding.yaml)", flush=True)
    if open_browser:
        try:
            import webbrowser

            webbrowser.open(url)
        except Exception:                                # noqa: BLE001  (the address is printed above)
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main():
    return serve(Panel(), open_browser="--no-browser" not in sys.argv)


if __name__ == "__main__":
    sys.exit(main())
