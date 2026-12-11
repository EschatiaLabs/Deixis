"""Play real Deixis turns on a running demo and record every turn.

For every Deixis turn the script saves the exact frame the page posted (PNG)
and its size, the instruction, the raw answer, the answer point mapped to stage
pixels, the element under that point, the engine's move (target id and box)
and the page's hit verdict, next to the harness verdict (the point lies inside
the target box). It writes turns.json, a Markdown table (game, model: turns,
page hits, in target box, bench frame) and the frames under
demo/e2e/<stamp>-turns/.

  --url URL      the app to test (the Space). HF_TOKEN (env) is sent as an
                 Authorization header only to that host and is never printed
                 or written; the output folder is scanned for it at the end.
  --local        start the FAKE_MODEL app of this worktree's demo/dist instead.
  --forward URL  with --local: forward every model call to this endpoint.
  --oracle       with --local: answer every call with the centre of the element
                 the instruction names, a stand-in for a perfect model, so the
                 mapping, the click and the hit verdict are checked on CPU.
  --bench        render the same position with the bench renderer
                 (bench/games/make_items.py, desktop 1280 x 800, light) and
                 compare it with the sent frame: size, element boxes, pixels.
  --control      also send that bench render to the endpoint with the same
                 instruction, which tells a frame problem from a model miss.

Run:  python demo/scripts/turn-probe.py --url https://<your-space-host> --bench --control
      python demo/scripts/turn-probe.py --local --forward https://<your-space-host>
      python demo/scripts/turn-probe.py --local --oracle
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "bench"))
sys.path.insert(0, str(ROOT.parent / "bench" / "games"))
sys.path.insert(0, str(ROOT / "scripts"))

GAMES = ["fourrow", "sticks", "three"]
MODEL_IDS = {"0.8b": "deixis-0.8b", "4b": "deixis-4b"}
DESKTOP = {"name": "desktop", "width": 1280, "height": 800, "dpr": 1}
API = "/gradio/gradio_api/call/answer"
FAMILY = {"fourrow": "point_col", "sticks": "point_stick", "three": "point_cell_empty"}
ORDINALS = {"row": "ORD_ROWS", "stick": "ORD_STICKS"}

READY_JS = """() => {
  const frame = document.querySelector('iframe');
  const doc = frame && frame.contentDocument;
  return Boolean(doc && doc.body && doc.body.dataset.deixisReady === '1');
}"""

TURNS_JS = "() => window.__deixisTurns || []"

# Every element id with its box in stage pixels, and the id under a stage point
# (the demo's iframe when framed, else the page itself).
GEOMETRY_JS = """({ point, framed }) => {
  const doc = framed ? document.querySelector('iframe').contentDocument : document;
  const boxes = {};
  doc.querySelectorAll('[data-deixis-id]').forEach((el) => {
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    boxes[el.getAttribute('data-deixis-id')] = [r.left, r.top, r.right, r.bottom];
  });
  const hit = doc.elementFromPoint(point[0], point[1]);
  return { boxes, at: hit ? (hit.closest('[data-deixis-id]')?.getAttribute('data-deixis-id') ?? null) : null };
}"""

# The position the board shows, read from the rendered board as the bench
# position object of that game (while the game is still running).
POSITION_JS = {
    "fourrow": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      const grid = Array.from({ length: 6 }, () => Array(7).fill(0));
      let last = null, moves = 0;
      doc.querySelectorAll('.board .cell').forEach((cell) => {
        const [c, r] = cell.getAttribute('data-deixis-id').split('_').slice(2).map(Number);
        const disc = cell.querySelector('.disc');
        if (!disc) return;
        grid[r - 1][c - 1] = disc.classList.contains('p1') ? 1 : 2;
        moves += 1;
        if (disc.classList.contains('last')) last = [c - 1, r - 1];
      });
      return { grid, turn: doc.querySelector('#turnpill .dot').classList.contains('p1') ? 1 : 2, win: null, last, moves };
    }""",
    "sticks": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      const rows = [1, 2, 3, 4].map((r) => doc.querySelectorAll(`[data-deixis-id^="sticks_stick_${r}_"]`).length);
      return { rows, turn: doc.querySelector('#turnpill .dot').classList.contains('p1') ? 1 : 2,
        moves: Number(doc.getElementById('movepill').textContent.replace(/\\D/g, '')), winner: 0 };
    }""",
    "three": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      const grid = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      let moves = 0;
      doc.querySelectorAll('.tcell').forEach((cell) => {
        const [r, c] = cell.getAttribute('data-deixis-id').split('_').slice(2).map(Number);
        if (cell.querySelector('.x')) { grid[r - 1][c - 1] = 1; moves += 1; }
        else if (cell.querySelector('.o')) { grid[r - 1][c - 1] = 2; moves += 1; }
      });
      return { grid, turn: doc.querySelector('#turnpill .dot').classList.contains('p1') ? 1 : 2, win: null, moves };
    }""",
}

LEGAL_JS = {
    "fourrow": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      const cells = Array.from(doc.querySelectorAll('.board .cell'));
      let best = -1, bestCount = 7;
      for (let c = 0; c < 7; c += 1) {
        let filled = 0;
        for (let r = 0; r < 6; r += 1) if (cells[r * 7 + c].querySelector('.disc')) filled += 1;
        if (filled < 6 && filled < bestCount) { best = c; bestCount = filled; }
      }
      return best >= 0 ? `fourrow_col_${best + 1}` : null;
    }""",
    "sticks": """(seed) => {
      const doc = document.querySelector('iframe').contentDocument;
      const sticks = Array.from(doc.querySelectorAll('.stick'));
      if (!sticks.length) return null;
      return sticks[seed % sticks.length].getAttribute('data-deixis-id');
    }""",
    "three": """(seed) => {
      const doc = document.querySelector('iframe').contentDocument;
      const empty = Array.from(doc.querySelectorAll('.tcell')).filter((el) => !el.querySelector('svg'));
      if (!empty.length) return null;
      return empty[seed % empty.length].getAttribute('data-deixis-id');
    }""",
}

CLICK_JS = """(id) => {
  const el = document.querySelector('iframe').contentDocument.querySelector(`[data-deixis-id="${id}"]`);
  if (!el) throw new Error(`no element ${id}`);
  el.click();
}"""

COUNT_JS = {
    "fourrow": "() => document.querySelector('iframe').contentDocument.querySelectorAll('.disc').length",
    "sticks": "() => document.querySelector('iframe').contentDocument.querySelectorAll('.stick').length",
    "three": "() => document.querySelector('iframe').contentDocument.querySelectorAll('#tgrid svg').length",
}

OVER_JS = {
    "fourrow": """() => { const doc = document.querySelector('iframe').contentDocument;
      const win = doc.getElementById('winline');
      return Boolean((win && win.style.display !== 'none') || doc.querySelectorAll('.disc').length >= 42); }""",
    "sticks": "() => document.querySelector('iframe').contentDocument.querySelectorAll('.stick').length === 0",
    "three": """() => { const doc = document.querySelector('iframe').contentDocument;
      const win = doc.getElementById('winline');
      return Boolean((win && win.style.display !== 'none') || doc.querySelectorAll('#tgrid svg').length >= 9); }""",
}


# ---------------------------------------------------------------- endpoint

def parse_events(text: str) -> dict[str, str]:
    events: dict[str, str] = {}
    for block in text.split("\n\n"):
        event = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = line.removeprefix("data: ")
        if event:
            events[event] = data or ""
    return events


class Endpoint:
    """Direct calls to the Space endpoint; the token goes to that host only."""

    def __init__(self, base: str, token: str | None):
        self.base = base.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.token = token

    def _open(self, path: str, body: bytes | None, timeout: int):
        headers = {"Content-Type": "application/json"}
        request = urllib.request.Request(self.base + path, data=body, headers=headers, method="POST" if body else "GET")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        return urllib.request.urlopen(request, timeout=timeout)

    def answer(self, png: bytes, instruction: str, model: str, task: str = "click") -> dict:
        data_url = "data:image/png;base64," + base64.b64encode(png).decode()
        body = json.dumps({"data": [{"url": data_url}, instruction, task, model]}).encode()
        try:
            with self._open(API, body, 90) as response:
                event_id = json.load(response)["event_id"]
            with self._open(f"{API}/{event_id}", None, 180) as stream:
                text = stream.read().decode()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"the endpoint answered {exc.code}") from None
        events = parse_events(text)
        if "complete" not in events:
            raise RuntimeError(events.get("error") or "the endpoint stream ended without a result")
        (payload,) = json.loads(events["complete"])
        return payload


def png_size(data: bytes) -> tuple[int, int]:
    import struct

    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError("the posted frame is not a PNG")
    return struct.unpack(">II", data[16:24])


def in_box(answer: object, box: list[float] | None, size: tuple[int, int]) -> bool | None:
    """The harness rule for a click: the point lies inside the target box."""
    if answer is None or answer == "not_found":
        return False
    if not box:
        return None
    width, height = size
    x, y = answer[0] / 1000, answer[1] / 1000
    return box[0] / width <= x <= box[2] / width and box[1] / height <= y <= box[3] / height


# ---------------------------------------------------------------- instruction vs bench

def match_template(game: str, instruction: str, lang: str) -> tuple[str, dict[str, str]] | tuple[None, None]:
    """The bench template an instruction fills, with its placeholder values."""
    import instructions

    for template in instructions.TEMPLATES[game][FAMILY[game]][lang]:
        parts = re.split(r"\{(\w+)\}", template)
        regex = "".join(re.escape(part) if index % 2 == 0 else r"(.+?)" for index, part in enumerate(parts))
        match = re.fullmatch(regex, instruction)
        if match:
            return template, dict(zip(parts[1::2], match.groups(), strict=True))
    return None, None


def target_from_instruction(game: str, instruction: str, lang: str) -> str | None:
    """The element id the instruction names; digits stay, ordinal words are looked up."""
    import instructions

    _template, values = match_template(game, instruction, lang)
    numbers: dict[str, int | None] = {}
    for key, value in (values or {}).items():
        if value.isdigit():
            numbers[key] = int(value)
        elif key in ("ord_row", "row"):
            numbers["row"] = next((i + 1 for i, word in enumerate(instructions.ORD_ROWS[lang]) if word == value), None)
        elif key in ("ord_stick", "stick"):
            numbers["stick"] = next((i + 1 for i, word in enumerate(instructions.ORD_STICKS[lang]) if word == value), None)
        elif key == "col":
            numbers["col"] = None
        elif key == "cell":
            index = next((i for i, name in enumerate(instructions.CELLS[lang]) if name == value), -1)
            numbers["row"], numbers["col"] = (index // 3 + 1, index % 3 + 1) if index >= 0 else (None, None)
    if game == "fourrow":
        return f"fourrow_col_{numbers['col']}" if numbers.get("col") else None
    if game == "sticks":
        row, stick = numbers.get("row"), numbers.get("stick")
        return f"sticks_stick_{row}_{stick}" if row and stick else None
    row, col = numbers.get("row"), numbers.get("col")
    return f"three_cell_{row}_{col}" if row and col else None


def template_eval(game: str, lang: str, template: str | None) -> tuple[float | None, int]:
    """Accuracy the games evals measured for a template (template-table.json)."""
    table = json.loads((ROOT / "src" / "data" / "template-table.json").read_text(encoding="utf-8"))
    for row in table["games"][game][lang][FAMILY[game]]:
        if row["template"] == template:
            return row["accuracy"], row["n"]
    return None, 0


# ---------------------------------------------------------------- page helpers

def goto(page: Page, url: str, stats: dict) -> None:
    for attempt in range(5):
        try:
            page.goto("about:blank")
            page.goto(url)
            return
        except Exception:
            stats["goto_retries"] += 1
            if attempt == 4:
                raise
            time.sleep(1)


BENCH_READY_JS = "() => document.body.dataset.deixisReady === '1'"


def open_until_ready(page: Page, url: str, ready_js: str, stats: dict, attempts: int = 4) -> None:
    """Open a page until it reports ready; loads on this host abort at random."""
    for attempt in range(attempts):
        goto(page, url, stats)
        try:
            page.wait_for_function(ready_js, timeout=10_000)
            return
        except Exception:  # noqa: BLE001  # a failed check means not ready; retry
            stats["reloads"] += 1
    raise RuntimeError(f"{url} never became ready")


def count(page: Page, game: str) -> int:
    return int(page.evaluate(COUNT_JS[game]))


def is_over(page: Page, game: str) -> bool:
    return bool(page.evaluate(OVER_JS[game]))


def play_turns(page: Page, game: str, wanted: int, seed: int, stats: dict, frame_count, on_turn) -> list[dict]:
    """Play as the person until `wanted` Deixis turns are recorded or the game ends.

    Returns the turn records. Each carries the board position the page showed
    when its frame was taken (read right after the person's move, before the
    engine replies) and the index of its last posted frame in the capture list:
    the page retries a failed call once, so a turn can post two frames.
    """
    rng = random.Random(seed)
    turns = lambda: page.evaluate(TURNS_JS)
    before_all = len(turns())
    positions: list[dict] = []
    frames_of: list[int | None] = []
    while len(turns()) - before_all < wanted and not is_over(page, game):
        target = page.evaluate(LEGAL_JS[game], rng.randrange(1000))
        if not target:
            break
        before = count(page, game)
        before_turns = len(turns())
        first_frame = frame_count()
        page.evaluate(CLICK_JS, target)
        # The click reaches the page's handler through a message: wait for the board to show it.
        settled = time.time() + 10
        while time.time() < settled and count(page, game) == before and not is_over(page, game):
            time.sleep(0.05)
        position = page.evaluate(POSITION_JS[game])
        on_turn(page, position)
        deadline = time.time() + 90
        while time.time() < deadline:
            if is_over(page, game):
                break
            if count(page, game) != before and len(turns()) > before_turns:
                break
            time.sleep(0.2)
        else:
            stats["turn_errors"] += 1
            raise RuntimeError("the Deixis turn never completed")
        if len(turns()) > before_turns:
            positions.append(position)
            last_frame = frame_count() - 1
            frames_of.append(last_frame if last_frame >= first_frame else None)
    records = turns()[before_all:]
    for index, position in enumerate(positions):
        records[index].setdefault("position", position)
        records[index]["frame_index"] = frames_of[index]
    return records


def frame_page_url(base: str, row: dict) -> str:
    query = f"?play=1&theme=light&lang={row['lang']}&highlight=1#"
    return f"{base}/bench/games/{row['game']}.html{query}" + urllib.parse.quote(json.dumps(row["position"]))


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="the app to test, for example https://<your-space-host>")
    parser.add_argument("--local", action="store_true", help="start the FAKE_MODEL app and run against it")
    parser.add_argument("--forward", help="with --local: forward every model call to this endpoint")
    parser.add_argument("--oracle", action="store_true", help="with --local: a stand-in for a perfect model")
    parser.add_argument("--models", default="0.8b,4b")
    parser.add_argument("--games", default=",".join(GAMES))
    parser.add_argument("--lang", default="en")
    parser.add_argument("--turns", type=int, default=6, help="Deixis turns to record per game and model")
    parser.add_argument("--viewport", default="1440x900")
    parser.add_argument("--bench", action="store_true", help="compare each frame with the bench renderer")
    parser.add_argument("--control", action="store_true", help="send the bench render to the endpoint too")
    parser.add_argument("--block", choices=["abort", "stall"],
                        help="break every model call (abort it, or never answer it) to show the engine fallback")
    parser.add_argument("--out", type=Path, help="output folder (default demo/e2e/<stamp>-turns)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    games = [game for game in args.games.split(",") if game]
    models = [MODEL_IDS.get(part.strip(), part.strip()) for part in args.models.split(",") if part.strip()]
    width, height = (int(part) for part in args.viewport.split("x"))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or ROOT / "e2e" / f"{stamp}-turns"
    (out / "frames").mkdir(parents=True, exist_ok=True)

    server = None
    base = args.url
    if args.local:
        from space_server import start

        server, base = start()
    if not base:
        parser.error("--url is required unless --local is given")
    base = base.rstrip("/")
    token = os.environ.get("HF_TOKEN")

    forward = Endpoint(args.forward, token) if args.forward else None
    # The oracle answers from the element boxes of the board the frame shows.
    oracle: dict = {"game": None, "boxes": {}}
    # The app under test when it is remote: carries the token for the page requests
    # and, with --control, for the bench frames sent beside the page's own.
    direct = Endpoint(base, token) if args.url else None
    forwarded: dict[str, dict] = {}
    stats = {"goto_retries": 0, "reloads": 0, "turn_errors": 0, "forward_errors": 0}
    rows: list[dict] = []
    failures: list[str] = []

    def auth_headers(url: str) -> dict[str, str] | None:
        if token and direct and urllib.parse.urlparse(url).netloc == direct.host:
            return {"authorization": f"Bearer {token}"}
        return None

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            for model in models:
                context = browser.new_context(viewport={"width": width, "height": height})
                context.add_init_script(f"try {{ localStorage.setItem('deixis-model', '{model}') }} catch (e) {{}}")
                page = context.new_page()
                page.on("pageerror", lambda exc: failures.append(f"page error: {exc}"))
                frames: list[dict] = []

                def on_request(request, frames=frames):
                    if request.method == "POST" and request.url.endswith(API):
                        body = json.loads(request.post_data)
                        png = base64.b64decode(body["data"][0]["url"].split(",", 1)[1])
                        frames.append({"png": png, "size": png_size(png), "instruction": body["data"][1]})

                page.on("request", on_request)

                def is_call(url: str) -> bool:
                    path = urllib.parse.urlparse(url).path
                    return path == API or path.startswith(f"{API}/")

                if args.block:
                    def block_route(route):
                        if not is_call(route.request.url):
                            route.continue_()
                        elif args.block == "abort":
                            route.abort()
                        # "stall": the request is left unanswered, so the page's own timeout has to end the turn.

                    page.route("**/*", block_route)
                elif args.oracle:
                    def oracle_route(route, frames=frames):
                        request = route.request
                        if not is_call(request.url):
                            route.continue_()
                            return
                        if request.method == "POST":
                            body = json.loads(request.post_data)
                            png = base64.b64decode(body["data"][0]["url"].split(",", 1)[1])
                            frames.append({"png": png, "size": png_size(png)})
                            target = target_from_instruction(oracle["game"], body["data"][1], args.lang)
                            box = oracle["boxes"].get(target or "")
                            if box is None:
                                payload = {"answer": None, "raw": "", "gpu_seconds": 0}
                            else:
                                x = round((box[0] + box[2]) / 2 / DESKTOP["width"] * 1000)
                                y = round((box[1] + box[3]) / 2 / DESKTOP["height"] * 1000)
                                payload = {"answer": {"x": x, "y": y}, "raw": json.dumps({"x": x, "y": y}), "gpu_seconds": 0}
                            key = f"ev{len(forwarded)}"
                            forwarded[key] = payload
                            route.fulfill(status=200, content_type="application/json", body=json.dumps({"event_id": key}))
                            return
                        payload = forwarded.get(request.url.rsplit("/", 1)[-1], {})
                        if payload.get("answer") is None:
                            route.fulfill(status=200, content_type="text/event-stream",
                                          body="event: error\ndata: \"no element named by the instruction\"\n\n")
                        else:
                            route.fulfill(status=200, content_type="text/event-stream",
                                          body="event: complete\ndata: " + json.dumps([payload]) + "\n\n")

                    page.route("**/*", oracle_route)
                elif forward:
                    def forward_route(route):
                        request = route.request
                        if not is_call(request.url):
                            route.continue_()
                            return
                        if request.method == "POST":
                            body = json.loads(request.post_data)
                            try:
                                payload = forward.answer(
                                    base64.b64decode(body["data"][0]["url"].split(",", 1)[1]),
                                    body["data"][1], body["data"][3], body["data"][2])
                            except Exception as exc:  # noqa: BLE001  # a bad forward is counted and answered as an error
                                stats["forward_errors"] += 1
                                payload = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                            key = f"ev{len(forwarded)}"
                            forwarded[key] = payload
                            route.fulfill(status=200, content_type="application/json", body=json.dumps({"event_id": key}))
                            return
                        payload = forwarded.get(request.url.rsplit("/", 1)[-1], {})
                        if "error" in payload:
                            route.fulfill(status=200, content_type="text/event-stream",
                                          body="event: error\ndata: " + json.dumps(payload["error"]) + "\n\n")
                        else:
                            route.fulfill(status=200, content_type="text/event-stream",
                                          body="event: complete\ndata: " + json.dumps([payload]) + "\n\n")

                    page.route("**/*", forward_route)
                elif direct:
                    def add_auth(route):
                        extra = auth_headers(route.request.url)
                        route.continue_(headers={**route.request.headers, **extra} if extra else route.request.headers)

                    page.route("**/*", add_auth)

                for game in games:
                    oracle["game"] = game
                    open_until_ready(page, f"{base}/#/game/{game}?mode=against&lang={args.lang}", READY_JS, stats)
                    page.wait_for_timeout(400)
                    page.evaluate("() => { window.__deixisTurns = []; }")
                    frames.clear()
                    try:
                        records = play_turns(
                            page, game, args.turns, args.seed + GAMES.index(game), stats, lambda frames=frames: len(frames),
                            lambda _page, _position, page=page: oracle.update(
                                boxes=page.evaluate(GEOMETRY_JS, {"point": [0, 0], "framed": True})["boxes"]),
                        )
                    except Exception as exc:  # noqa: BLE001  # per-game failures are recorded, the run goes on
                        failures.append(f"{game}/{model}: {exc}")
                        continue
                    if not records:
                        failures.append(f"{game}/{model}: no Deixis turn was recorded")
                    for index, record in enumerate(records):
                        row = {"game": game, "model": model, "lang": args.lang, "turn": index, **record}
                        frame_index = row.pop("frame_index", None)
                        if frame_index is not None and frame_index < len(frames):
                            name = f"{game}_{model}_t{index}.png"
                            (out / "frames" / name).write_bytes(frames[frame_index]["png"])
                            row.update({"frame": f"frames/{name}", "frame_size": list(frames[frame_index]["size"])})
                        rows.append(row)
                context.close()

            for row in rows:
                size = tuple(row.get("frame_size") or (DESKTOP["width"], DESKTOP["height"]))
                answer = row.get("answer")
                row["point_px"] = (
                    [round(answer[0] / 1000 * size[0], 1), round(answer[1] / 1000 * size[1], 1)]
                    if isinstance(answer, list) and len(answer) == 2 else None
                )
                template, _values = match_template(row["game"], row["instruction"], row["lang"])
                row["template"] = template
                row["instruction_in_bench"] = template is not None
                row["template_eval_accuracy"], row["template_eval_n"] = template_eval(row["game"], row["lang"], template)
                row["target_from_instruction"] = target_from_instruction(row["game"], row["instruction"], row["lang"])
                row["target_id"] = row.get("targetId") or row["target_from_instruction"]
                box = row.get("targetBox")
                row["in_target_box"] = in_box(answer, box, size) if box else None

            # Geometry on the demo's own bench page at 1280 x 800: every element box and the element under the point.
            positioned = [row for row in rows if row.get("position") and row.get("point_px") is not None]
            if positioned:
                context = browser.new_context(viewport={"width": DESKTOP["width"], "height": DESKTOP["height"]})
                page = context.new_page()
                for row in positioned:
                    open_until_ready(page, frame_page_url(base, row), BENCH_READY_JS, stats)
                    geometry = page.evaluate(GEOMETRY_JS, {"point": row["point_px"], "framed": False})
                    row["demo_element_at_point"] = geometry["at"]
                    row["demo_target_box"] = geometry["boxes"].get(row["target_id"])
                    if row.get("in_target_box") is None:
                        row["in_target_box"] = in_box(row.get("answer"), row["demo_target_box"], tuple(row["frame_size"]))
                context.close()

            # The bench renderer on the same position: sizes, boxes, the element under the point, pixels.
            if args.bench or args.control:
                import make_items
                import render

                bench_browser = render.launch_browser(playwright)
                try:
                    for row in positioned:
                        name = f"{row['game']}_{row['model']}_t{row['turn']}"
                        screen = make_items.render_screen(
                            bench_browser, game=row["game"], locale=row["lang"], viewport=DESKTOP, theme="light",
                            position=row["position"], screen_id=name, out_dir=out / "bench",
                        )
                        boxes = {element["id"]: element["bbox"] for element in screen["elements"]}
                        x, y = row["point_px"]
                        row["bench_image"] = f"bench/{screen['image']}"
                        row["bench_image_size"] = screen["image_size"]
                        row["bench_target_box"] = boxes.get(row["target_id"])
                        row["bench_element_at_point"] = next(
                            (element_id for element_id, box in boxes.items() if box[0] <= x <= box[2] and box[1] <= y <= box[3]),
                            None,
                        )
                        row["target_box_matches_bench"] = (
                            [round(v) for v in row["demo_target_box"]] == row["bench_target_box"]
                            if row.get("demo_target_box") and row["bench_target_box"] else None
                        )
                        row["same_size_as_bench"] = screen["image_size"] == row["frame_size"]
                        if args.control and direct:
                            control = direct.answer((out / row["bench_image"]).read_bytes(), row["instruction"], row["model"])
                            row["control_raw"], row["control_answer"] = control["raw"], control["answer"]
                            row["control_in_target_box"] = in_box(control["answer"], row["bench_target_box"], tuple(screen["image_size"]))
                finally:
                    bench_browser.close()

            try:
                from PIL import Image, ImageChops
            except ImportError:
                Image = None
            if Image is not None:
                for row in rows:
                    if not (row.get("frame") and row.get("bench_image") and row.get("same_size_as_bench")):
                        continue
                    sent = Image.open(out / row["frame"]).convert("RGB")
                    reference = Image.open(out / row["bench_image"]).convert("RGB")
                    histogram = ImageChops.difference(sent, reference).convert("L").histogram()
                    total = sent.size[0] * sent.size[1]
                    row["pixels_differing_pct"] = round(100 * (total - histogram[0]) / total, 3)
                    row["pixels_differing_24_pct"] = round(100 * sum(histogram[24:]) / total, 3)
        finally:
            browser.close()

    if server:
        server.terminate()
        server.wait(timeout=10)

    if token:
        for path in out.rglob("*"):
            if path.is_file() and token.encode() in path.read_bytes():
                failures.append(f"the HF token leaked into {path}")

    for row in rows:
        row.pop("png", None)
    (out / "turns.json").write_text(json.dumps({
        "url": base, "forward": args.forward, "oracle": args.oracle, "lang": args.lang,
        "viewport": [width, height], "seed": args.seed,
        "rows": rows, "errors": failures, "network": stats,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    summary: dict[tuple[str, str], dict] = {}
    for row in rows:
        entry = summary.setdefault(
            (row["game"], row["model"]),
            {"turns": 0, "hits": 0, "in_box": 0, "control": 0, "control_n": 0, "errors": 0, "templates": {}},
        )
        entry["turns"] += 1
        entry["hits"] += 1 if row.get("hit") is True else 0
        entry["in_box"] += 1 if row.get("in_target_box") else 0
        entry["errors"] += 1 if row.get("error") else 0
        if row.get("control_in_target_box") is not None:
            entry["control_n"] += 1
            entry["control"] += 1 if row["control_in_target_box"] else 0
        if row.get("template"):
            entry["templates"][row["template"]] = (row.get("template_eval_accuracy"), row.get("template_eval_n"))

    lines = ["| game | model | turns | page hits | point in target box | bench frame in box | instruction (eval acc, n) |",
             "|---|---|---|---|---|---|---|"]
    for (game, model), entry in summary.items():
        control = f"{entry['control']}/{entry['control_n']}" if entry["control_n"] else "-"
        templates = "; ".join(
            f"`{template}` ({acc}, {n})" if acc is not None else f"`{template}`"
            for template, (acc, n) in entry["templates"].items()
        ) or "-"
        lines.append(
            f"| {game} | {model} | {entry['turns']} | {entry['hits']} | {entry['in_box']} | {control} | {templates} |"
        )
    table = "\n".join(lines)
    (out / "table.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    cell = lambda value: str(value).replace("|", "/").replace("\n", " ")
    per_turn = ["| game | model | turn | instruction | raw answer | element at point | engine move | page verdict | why | s |",
                "|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        verdict = "hit" if row.get("hit") is True else "miss"
        why = row.get("reason") or ""
        if row.get("error"):
            why = f"{why}: {row['error']}" if why else row["error"]
        per_turn.append(
            f"| {row['game']} | {row['model']} | {row['turn']} | {cell(row.get('instruction'))} | {cell(row.get('raw'))} "
            f"| {row.get('elementAt') or '-'} | {row.get('target_id') or '-'} | {verdict} | {cell(why) or '-'} "
            f"| {round(row.get('latencyMs', 0) / 1000, 1)} |"
        )
    (out / "turns.md").write_text("\n".join(per_turn) + "\n", encoding="utf-8")
    print("\n".join(per_turn))
    print(f"outputs in {out}")
    if failures:
        print("failures:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
