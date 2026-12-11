"""End-to-end check of the demo against a running Space (or a local fake app).

For every game x mode x model x viewport (1440x900 and 390x844) the script
plays full games to the end as the person, records every Deixis turn
(instruction, raw answer, parsed point, hit or miss with its reason, latency)
from window.__deixisTurns, and asserts: the game reaches its end state, the
board changes after every move, no console error, no turn waits more than
60 s, and the restart button gives a fresh board. Fourfall, Stickrows and
Threefold run "Play against Deixis" and "Ask for guidance" (5 Guide asks per
game); Minefield runs "Ask for guidance" (5 asks) and "Let Deixis play" to the
end. The matrix runs in English; Turkish and German each play one game of
every game at phone size. Every first game is shot mid-play and at its end.
The Live page gets 12 DeixisBench items (2 per language, click/box/drag/
not_found mixed) through the file picker, plus one paste and one drop, scored
with the harness rule.

The tables give, per game x mode x model x viewport, the turns, hits, misses
by reason and the hit rate with its Wilson 95% interval, and per game x model
the pooled rate next to the games bench eval rate. A quota or queue answer
from the Space stops the run at once.

The host changes its network under the browser (Docker veth interfaces), so
Chromium fails loads and calls with net::ERR_* at random. The script retries
those and keeps them apart from real errors (model error, wrong state, game
stuck): a page load is retried up to 10 times on a navigation error or a
failed asset; a board that is not ready for 10 s, or that rendered without one
of its files, is reloaded (same URL, same mode, the game starts fresh) up to 8
times; an automatic turn whose call fails on the network is asked once more
outside the page and scored by the target box; an ask button is clicked up to
4 times. A unit whose retries run out on the network is listed as not
verified. The run passes only when real errors are 0 and every unit ran.

--budget small runs one game per unit, full runs three (--rounds sets it).

The HF token (HF_TOKEN env) is sent as an Authorization header only to the
--url host and is never printed or written; the output directory is scanned
for it at the end.

Run locally:  python3 demo/scripts/e2e-live.py --local --browser chromium
Against a Space: HF_TOKEN=... python3 demo/scripts/e2e-live.py --url https://<your-space-host>
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.parse
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
BENCH = Path(os.environ.get("DEIXIS_BENCH_V2", ROOT.parent / "bench" / "out-v2"))
GAMES = ["fourrow", "sticks", "three"]
MODES = ["against", "guide"]
MODEL_IDS = {"0.8b": "deixis-0.8b", "4b": "deixis-4b"}
LANGS_LIVE = ["en", "tr", "de", "ja", "ko", "zh"]
TURN_BUDGET_MS = 600_000
API_PATH = "/gradio/gradio_api"
GOTO_RETRIES = 10          # navigation retries when a load fails
BOARD_WAIT_S = 10          # a board not ready for this long is reloaded
MAX_RELOADS = 8
ASK_TRIES = 4              # how often an ask button is clicked while its call fails on the network
ASSET_SETTLE_S = 2         # how long a load waits for the page's own requests
POLL_S = 0.25
TURN_TIMEOUT_S = 300

# The board root of each bench page (it stays in the DOM after the game ends) and its cells
# (they show the first render happened; Stickrows has none left once it ends).
ROOT_SEL = {"fourrow": "#board", "sticks": "#rowsbox", "three": "#tgrid", "mines": "#mgrid"}
CELL_SEL = {"fourrow": ".board .cell", "sticks": ".stick", "three": ".tcell", "mines": ".mcell.cov"}
COUNT_SEL = {"fourrow": ".disc", "sticks": ".stick", "three": "#tgrid svg", "mines": ".mcell.open"}
FRESH_COUNT = {"fourrow": 0, "sticks": 16, "three": 0}
VIEWPORTS = {"desktop": {"width": 1440, "height": 900}, "phone": {"width": 390, "height": 844}}
# The button labels and the Minefield end markers of each UI language (src/app/i18n.tsx).
LABELS = {
    "en": {"guide": "Guide", "new": "New game", "ask": "Ask Deixis",
           "end": ("Deixis cleared the board", "Deixis hit a mine")},
    "tr": {"guide": "İpucu", "new": "Yeni oyun", "ask": "Deixis'e sor",
           "end": ("Deixis tüm hücreleri açtı", "Deixis mayına bastı")},
    "de": {"guide": "Tipp", "new": "Neues Spiel", "ask": "Deixis fragen",
           "end": ("Deixis hat alle Zellen geöffnet", "Deixis hat eine Mine getroffen")},
}
# Click rates on the games bench (refusal prompt), to set the live per-turn hit rates against.
EVAL_RATE = {
    "deixis-0.8b": {"sticks": 0.887, "three": 0.967, "fourrow": 0.873, "mines": 0.593},
    "deixis-4b": {"sticks": 0.993, "three": 0.967, "fourrow": 0.977, "mines": 0.767},
}
# The same click evals cut down to what the demo sends: the instruction family it asks with, the
# render the demo sends (desktop 1280 x 800; mobile for Stickrows) and the items in English, Turkish and German.
# (correct, items) from runs/games/a0gs2-click and a9gs2-click over bench/games/out/items.jsonl.
# Stickrows is sent as the mobile render (780 x 1688), so its row is the mobile slice; on the desktop
# render the 0.8B hits 11/24 and the 4B 23/24.
EVAL_SAME_FRAME = {
    "deixis-0.8b": {"fourrow": (31, 31), "sticks": (26, 29), "three": (27, 27), "mines": (20, 40)},
    "deixis-4b": {"fourrow": (31, 31), "sticks": (29, 29), "three": (26, 27), "mines": (30, 40)},
}
# A ZeroGPU quota or queue answer: the run stops there and is not retried.
QUOTA_ERROR = re.compile(r"quota|queue", re.IGNORECASE)

# How a model call fails on the network, in the page's own words.
NET_ERROR = re.compile(
    r"failed to fetch|load failed|networkerror|network connection|to be offline"
    r"|answer (call|result) failed: 50[234]|stream ended without a result|net::ERR_|reading 'start'",
    re.IGNORECASE,
)

READY_JS = """(sel) => {
  const frame = document.querySelector('iframe');
  const doc = frame && frame.contentDocument;
  const win = frame && frame.contentWindow;
  return Boolean(doc && doc.body && typeof win.deixisRender === 'function' && doc.querySelector(sel));
}"""

RENDERED_JS = """(sel) => {
  const doc = document.querySelector('iframe').contentDocument;
  return Boolean(doc && doc.body && doc.querySelector(sel));
}"""

MOUNTED_JS = "() => { const root = document.getElementById('root'); return Boolean(root && root.childElementCount > 0); }"

COUNT_JS = """(sel) => {
  const doc = document.querySelector('iframe').contentDocument;
  return doc.querySelectorAll(sel).length;
}"""

COVERED_JS = "() => document.querySelector('iframe').contentDocument.querySelectorAll('.mcell.cov').length"

CLICK_JS = """(id) => {
  const doc = document.querySelector('iframe').contentDocument;
  const el = doc.querySelector(`[data-deixis-id="${id}"]`);
  if (!el) throw new Error(`no element ${id}`);
  el.click();
}"""

LEGAL_JS = {
    "fourrow": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      const cells = Array.from(doc.querySelectorAll('.board .cell'));
      const discs = doc.querySelectorAll('.disc').length;
      let best = -1;
      let bestCount = 7;
      for (let c = 0; c < 7; c += 1) {
        let filled = 0;
        for (let r = 0; r < 6; r += 1) {
          if (cells[r * 7 + c] && cells[r * 7 + c].querySelector('.disc')) filled += 1;
        }
        if (filled < 6 && filled < bestCount) { best = c; bestCount = filled; }
      }
      return best >= 0 ? { id: `fourrow_col_${best + 1}`, after: discs + 1 } : null;
    }""",
    "sticks": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      const sticks = Array.from(doc.querySelectorAll('.stick'));
      if (!sticks.length) return null;
      const pick = sticks[Math.floor(Math.random() * sticks.length)];
      const row = pick.parentElement.querySelectorAll('.stick').length;
      const take = row - Number(pick.getAttribute('data-deixis-id').split('_').pop()) + 1;
      return { id: pick.getAttribute('data-deixis-id'), after: sticks.length - take };
    }""",
    "three": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      const empty = Array.from(doc.querySelectorAll('.tcell')).filter((el) => !el.querySelector('svg'));
      if (!empty.length) return null;
      const pick = empty[Math.floor(Math.random() * empty.length)];
      return { id: pick.getAttribute('data-deixis-id'), after: doc.querySelectorAll('#tgrid svg').length + 1 };
    }""",
}

OVER_JS = {
    "fourrow": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      const win = doc.getElementById('winline');
      return Boolean((win && win.style.display !== 'none') || doc.querySelectorAll('.disc').length >= 42);
    }""",
    "sticks": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      return doc.querySelectorAll('.stick').length === 0;
    }""",
    "three": """() => {
      const doc = document.querySelector('iframe').contentDocument;
      const win = doc.getElementById('winline');
      return Boolean((win && win.style.display !== 'none') || doc.querySelectorAll('#tgrid svg').length >= 9);
    }""",
}

MINES_OVER_JS = """() => {
  const doc = document.querySelector('iframe').contentDocument;
  const dot = doc.querySelector('#statuspill .dot');
  return dot ? dot.className.includes('won') || dot.className.includes('lost') : false;
}"""

REVEAL_JS = """() => {
  const doc = document.querySelector('iframe').contentDocument;
  const cells = Array.from(doc.querySelectorAll('.mcell.cov'));
  if (!cells.length) return null;
  return cells[Math.floor(Math.random() * cells.length)].getAttribute('data-deixis-id');
}"""

TURNS_JS = "() => window.__deixisTurns || []"
CLEAR_TURNS_JS = "() => { window.__deixisTurns = []; }"
POP_TURN_JS = "() => { window.__deixisTurns.pop(); }"
REPAIR_TURN_JS = """({ index, replayed }) => {
  const record = window.__deixisTurns[index];
  delete record.error;
  delete record.reason;
  Object.assign(record, replayed, { retried: true });
}"""
MARK_RETRY_JS = "({ index }) => { window.__deixisTurns[index].retry_failed = true; }"

PASTE_JS = """async (dataUrl) => {
  const res = await fetch(dataUrl);
  const blob = await res.blob();
  const file = new File([blob], "paste.png", { type: "image/png" });
  const dt = new DataTransfer();
  dt.items.add(file);
  document.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt }));
}"""

DROP_JS = """async ({ selector, dataUrl }) => {
  const res = await fetch(dataUrl);
  const blob = await res.blob();
  const file = new File([blob], "drop.png", { type: "image/png" });
  const dt = new DataTransfer();
  dt.items.add(file);
  document.querySelector(selector).dispatchEvent(
    new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt }));
}"""


class Reloaded(Exception):
    """The page was reloaded after a network failure; the game started fresh."""


class NetworkGiveUp(Exception):
    """The retries for a network failure ran out; the unit is not verified, the demo is not at fault."""


class QuotaStop(BaseException):
    """The Space answered with a quota or queue error; the run stops."""


def check_quota(record: dict) -> None:
    error = record.get("error") or ""
    if QUOTA_ERROR.search(error):
        raise QuotaStop(error)


class Watch:
    """One page: its network failures, the retries made for them and the model calls it made."""

    def __init__(self, page: Page, base: str, token: str | None, failures: list[str], console_errors: bool = False) -> None:
        self.page = page
        self.base = base
        self.host = urllib.parse.urlparse(base).netloc
        self.token = token
        self.failures = failures
        self.label = ""
        self.loaded_at = time.time()
        self.reloads = 0                                        # since the last goto
        self.retries = {"goto": 0, "reload": 0, "call": 0}      # those a network failure explains
        self.failed: list[tuple[float, str, str, bool]] = []    # request start, path, error, can stall a game
        self.pending: dict[object, tuple[float, bool]] = {}     # request -> start, can stall a game
        self.call_failed: list[float] = []                      # when a model call failed on the transport
        self.call_errors: Counter = Counter()                   # the transport errors of the model calls
        self.giveups = 0                                        # asks that failed on the network on every try
        self.call_open = 0                                     # model requests in flight
        self.calls: deque[dict] = deque(maxlen=12)              # the latest model calls with their bodies
        self.started = 0                                        # model requests started
        self.posts = 0                                          # model calls made (one POST each)
        self.console: list[tuple[float, str]] = []              # when, console errors that are not network failures
        self.console_net: Counter = Counter()
        self.events: list[dict] = []                            # the reloads
        self.streams: list = []                                 # finished answer streams not read yet
        self.gpu_seconds = 0.0                                  # the endpoint's own time over the answers read
        self.gpu_calls = 0
        page.on("request", self.on_request)
        page.on("requestfinished", lambda request: self.on_end(request, None))
        page.on("requestfailed", lambda request: self.on_end(request, request.failure))
        # Console errors are read on the game pages, as before; the other pages read page errors only.
        if console_errors:
            page.on("console", self.on_console)
        page.on("pageerror", lambda exc: self.on_error_text(str(exc)))
        if token:
            page.route("**/*", self.add_auth)

    def add_auth(self, route) -> None:
        if urllib.parse.urlparse(route.request.url).netloc == self.host:
            route.continue_(headers={**route.request.headers, "authorization": f"Bearer {self.token}"})
        else:
            route.continue_()

    def on_request(self, request) -> None:
        if urllib.parse.urlparse(request.url).netloc != self.host:
            return
        critical = request.resource_type not in ("font", "image")
        if is_call(request.url):
            self.started += 1
            self.call_open += 1
            if request.method == "POST":
                self.posts += 1
                data = json.loads(request.post_data or "{}")["data"]
                self.calls.append({"instruction": data[1], "model": data[3], "body": request.post_data})
        else:
            self.pending[request] = (time.time(), critical)

    def on_end(self, request, failure: str | None) -> None:
        if urllib.parse.urlparse(request.url).netloc != self.host:
            return
        if is_call(request.url):
            self.call_open = max(0, self.call_open - 1)
            # ERR_ABORTED is the page cancelling or timing out its own call.
            if failure and "ERR_ABORTED" not in failure:
                self.call_failed.append(time.time())
                self.call_errors[failure] += 1
            elif not failure and request.method == "GET":
                self.streams.append(request)
            return
        started, critical = self.pending.pop(request, (time.time(), True))
        if failure:
            self.failed.append((started, urllib.parse.urlparse(request.url).path, failure, critical))

    def on_console(self, message) -> None:
        if message.type == "error":
            self.on_error_text(message.text)

    def on_error_text(self, text: str) -> None:
        if NET_ERROR.search(text):
            self.console_net[text] += 1
        else:
            self.console.append((time.time(), text))

    def console_errors(self) -> list[str]:
        """The console and page errors so far that no network failure explains; the list is emptied."""
        lines = sorted({text for _, text in self.console if "favicon" not in text})
        self.console.clear()
        return lines

    def assets_failed(self) -> list[tuple[str, str, bool]]:
        """This page load's own requests that failed on the network: path, error, can stall a game."""
        return [(path, error, critical) for started, path, error, critical in self.failed if started >= self.loaded_at]

    def evidence(self, critical_only: bool = False) -> str | None:
        """A network failure on this page load: a failed request, or one pending for BOARD_WAIT_S."""
        for path, error, critical in self.assets_failed():
            if critical or not critical_only:
                return f"{path} ({error})"
        now = time.time()
        for started, critical in self.pending.values():
            if started >= self.loaded_at and now - started >= BOARD_WAIT_S and (critical or not critical_only):
                return "a request pending for more than 10 s"
        return None

    def drain_gpu(self) -> float:
        """Read the finished answer streams (from the main flow, before the page navigates away) and
        add up the gpu_seconds the endpoint reported."""
        streams, self.streams = self.streams, []
        for request in streams:
            try:
                events = parse_event_stream(request.response().text())
                complete = next(event for event in events if event["event"] == "complete")
                self.gpu_seconds += float(json.loads(complete["data"])[0]["gpu_seconds"])
                self.gpu_calls += 1
            except Exception:  # noqa: BLE001, S110  # an unreadable stream is skipped; the run goes on
                pass
        return self.gpu_seconds

    def retry(self, kind: str) -> None:
        self.retries[kind] += 1

    def net_retries(self) -> int:
        return sum(self.retries.values())


def is_call(url: str) -> bool:
    return f"{API_PATH}/call/" in url


def turns(page: Page) -> list[dict]:
    return list(page.evaluate(TURNS_JS))


def ready(page: Page, game: str) -> bool:
    """The bench page and its script are there, at any point of the game."""
    try:
        return bool(page.evaluate(READY_JS, ROOT_SEL[game]))
    except Exception:  # noqa: BLE001  # any evaluate failure means not ready
        return False


def rendered(page: Page, game: str) -> bool:
    """The bench page drew its first position (only true of a fresh page)."""
    try:
        return bool(page.evaluate(RENDERED_JS, CELL_SEL[game]))
    except Exception:  # noqa: BLE001  # any evaluate failure means not ready
        return False


def count(page: Page, game: str) -> int:
    return int(page.evaluate(COUNT_JS, COUNT_SEL[game]))


def is_over(page: Page, game: str) -> bool:
    return bool(page.evaluate(OVER_JS[game]))


def goto(page: Page, url: str, watch: Watch) -> None:
    """Open the page; see load()."""
    watch.reloads = 0
    load(page, watch, url)


def load(page: Page, watch: Watch, url: str | None) -> None:
    """Go to `url`, or reload when None, until the app is up with its requests done: up to GOTO_RETRIES
    retries on a navigation error or a failed asset."""
    for attempt in range(GOTO_RETRIES + 1):
        try:
            watch.loaded_at = time.time()
            if url is None:
                page.reload()
            else:
                page.goto("about:blank")
                watch.loaded_at = time.time()
                page.goto(url)
            problem = mount_problem(page, watch)
        except Exception as exc:  # noqa: BLE001  # a failed probe is reported as a problem, not raised
            problem = str(exc).splitlines()[0]
        if problem is None:
            return
        if attempt == GOTO_RETRIES:
            network = "net::ERR_" in problem or problem.startswith("an asset failed")
            raise (NetworkGiveUp if network else RuntimeError)(
                f"{watch.label}: {'the reload' if url is None else url} did not load after "
                f"{GOTO_RETRIES} retries: {problem}")
        watch.retry("goto")
        time.sleep(1)


def mount_problem(page: Page, watch: Watch) -> str | None:
    """Why the app is not up after a load; None once it mounted with every request done."""
    deadline = time.time() + BOARD_WAIT_S
    while True:
        failed = watch.assets_failed()
        if any(critical for _, _, critical in failed):
            return f"an asset failed to load: {failed[0][0]} ({failed[0][1]})"
        try:
            if page.evaluate(MOUNTED_JS):
                break
        except Exception:  # noqa: BLE001, S110  # a failed check means not mounted yet; keep polling
            pass
        if time.time() >= deadline:
            return "the app did not mount"
        time.sleep(POLL_S)
    settle = time.time() + ASSET_SETTLE_S
    while any(started >= watch.loaded_at for started, _ in watch.pending.values()) and time.time() < settle:
        time.sleep(0.1)
    failed = watch.assets_failed()
    return f"an asset failed to load: {failed[0][0]} ({failed[0][1]})" if failed else None


def reload(page: Page, watch: Watch, what: str) -> None:
    """Reload the page on its own URL: the same game and mode start fresh. A network retry when a
    network failure was seen, a real error otherwise."""
    network = watch.evidence()
    if watch.reloads >= MAX_RELOADS:
        raise (NetworkGiveUp if network else RuntimeError)(f"{watch.label}: {what} after {MAX_RELOADS} reloads")
    watch.reloads += 1
    watch.events.append({"label": watch.label, "why": what, "network": network, "turns": turns(page)})
    if network:
        watch.retry("reload")
        # What a page said while its own files failed to load belongs to the network failure.
        for at, text in watch.console:
            if at >= watch.loaded_at:
                watch.console_net[text] += 1
        watch.console = [(at, text) for at, text in watch.console if at < watch.loaded_at]
    else:
        watch.failures.append(f"{watch.label}: {what} and no network failure was seen; reloaded")
    watch.drain_gpu()
    load(page, watch, None)


def wait_in_frame(page: Page, game: str | None, done, watch: Watch, what: str, *, stuck: bool = False,
                  timeout: float = BOARD_WAIT_S, calls_before: int | None = None, ready_fn=ready) -> bool:
    """Wait until done() holds in the frame; False when `timeout` passed.
    A board that is not ready for BOARD_WAIT_S is reloaded (the game starts fresh) and Reloaded is
    raised. With stuck=True the same follows when the board is ready but done() never holds, once a
    network failure that can stall a game was seen and no model call started since calls_before."""
    started = time.time()
    not_ready_since = None
    while True:
        try:
            if game is not None and not ready_fn(page, game):
                not_ready_since = not_ready_since or time.time()
            else:
                not_ready_since = None
                if done():
                    return True
        except Exception:  # noqa: BLE001  # a failed check counts as not ready
            not_ready_since = not_ready_since or time.time()
        now = time.time()
        if not_ready_since and now - not_ready_since >= BOARD_WAIT_S:
            reload(page, watch, f"{what}: the board was not ready for {BOARD_WAIT_S:.0f} s")
            raise Reloaded()
        if (stuck and game is not None and now - started >= BOARD_WAIT_S and watch.started == calls_before
                and watch.evidence(critical_only=True)):
            reload(page, watch, f"{what}: no change for {BOARD_WAIT_S:.0f} s")
            raise Reloaded()
        if now - started >= timeout:
            return False
        time.sleep(POLL_S)


def wait_board(page: Page, game: str, watch: Watch) -> None:
    """Wait for the board; one not ready for 10 s is reloaded (same URL, same mode; the game starts
    fresh), up to MAX_RELOADS times."""
    while True:
        try:
            if not wait_in_frame(page, game, lambda: True, watch, f"the {game} board did not render", ready_fn=rendered):
                raise RuntimeError(f"{watch.label}: the {game} board did not render")
            # A board that rendered without one of its files (a stylesheet, say) is not the board the
            # demo shows: load it again.
            if not any(critical for _, _, critical in watch.assets_failed()):
                return
            reload(page, watch, f"the {game} board rendered without one of its files")
        except Reloaded:
            continue


def wait_turn(page: Page, game: str, before: int, after_person: int, watch: Watch, calls_before: int) -> str:
    """Wait for the turn to settle: 'engine' once the engine reply changed the board beyond the
    person's move, 'over' when the person's move ended the game."""
    outcome: list[str] = []

    def settled() -> bool:
        current = count(page, game)
        if current == after_person and is_over(page, game):
            outcome.append("over")
        elif current != before and current != after_person:
            outcome.append("engine")
        return bool(outcome)

    if not wait_in_frame(page, game, settled, watch, "the board did not settle after the move", stuck=True,
                         timeout=TURN_TIMEOUT_S, calls_before=calls_before):
        raise RuntimeError(f"{watch.label}: the board did not settle after the move "
                           f"(count {before} -> {count(page, game)})")
    return outcome[0]


def wait_turn_count(page: Page, total: int, watch: Watch, game: str | None = None, calls_before: int | None = None) -> None:
    """Wait for Deixis turn `total` to be recorded."""
    if not wait_in_frame(page, game, lambda: len(turns(page)) >= total, watch,
                         f"the Deixis turn {total} never completed", stuck=True, timeout=TURN_TIMEOUT_S,
                         calls_before=calls_before):
        raise RuntimeError(f"{watch.label}: the Deixis turn {total} never completed")


def network_failure(record: dict, watch: Watch, since: float) -> bool:
    """A model call that failed on the network: by its error text or, where the page only says
    "the ask failed", by a transport failure seen since `since`."""
    error = record.get("error") or ""
    if NET_ERROR.search(error):
        return True
    return error == "the ask failed" and any(at >= since for at in watch.call_failed)


def parse_event_stream(text: str) -> list[dict]:
    events = []
    for block in text.split("\n\n"):
        event = ""
        data = ""
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = line[len("data: "):]
        if event:
            events.append({"event": event, "data": data})
    return events


def replay_call(page: Page, watch: Watch, body: str) -> dict | None:
    """Send a captured model call once more, outside the page: its answer and latency, or None."""
    headers = {"Content-Type": "application/json"}
    if watch.token:
        headers["authorization"] = f"Bearer {watch.token}"
    api = f"{watch.base}{API_PATH}/call/answer"
    started = time.time()
    try:
        call = page.context.request.post(api, data=body, headers=headers, timeout=TURN_BUDGET_MS)
        if not call.ok:
            return None
        event_id = call.json().get("event_id")
        if not event_id:
            return None
        stream = page.context.request.get(f"{api}/{event_id}", headers=headers, timeout=TURN_BUDGET_MS)
        if not stream.ok:
            return None
        complete = next((event for event in parse_event_stream(stream.text()) if event["event"] == "complete"), None)
        if not complete:
            return None
        payload = json.loads(complete["data"])[0]
    except Exception:  # noqa: BLE001  # any failure means no answer was read
        return None
    return {"answer": payload["answer"], "raw": payload["raw"], "latencyMs": round((time.time() - started) * 1000)}


def box_hit(answer: object, record: dict) -> bool:
    """The hit rule for a replayed answer: its point lies in the target's box on the frame."""
    box, size = record.get("targetBox"), record.get("frameSize")
    if not (isinstance(answer, dict) and "x" in answer and box and size):
        return False
    x, y = answer["x"] / 1000 * size[0], answer["y"] / 1000 * size[1]
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def settle_turns(page: Page, watch: Watch, seen: int, since: float) -> tuple[list[dict], int]:
    """The turn records written since `seen`. An automatic turn whose call failed on the network is
    tried once more outside the page; a failed record that stays is a real error."""
    records = turns(page)
    for index in range(seen, len(records)):
        record = records[index]
        error = record.get("error")
        if not error:
            continue
        check_quota(record)
        turn = f"Deixis turn {index + 1} ({record.get('instruction')})"
        if not network_failure(record, watch, since):
            watch.failures.append(f"{watch.label}: {turn}: {error}")
            continue
        watch.retry("call")
        call = next((entry for entry in reversed(watch.calls) if not entry.get("used")
                     and entry["instruction"] == record.get("instruction")
                     and entry["model"] == record.get("model")), None)
        replayed = replay_call(page, watch, call["body"]) if call else None
        if replayed is None:
            watch.failures.append(f"{watch.label}: {turn}: {error}; the retry failed")
            continue
        call["used"] = True
        replayed["hit"] = box_hit(replayed["answer"], record)
        page.evaluate(REPAIR_TURN_JS, {"index": index, "replayed": replayed})
    # Only the records checked above: one written during a replay waits for the next call.
    return turns(page)[seen:len(records)], len(records)


def ask_and_wait(page: Page, button: str, watch: Watch, game: str | None = None) -> dict:
    """Click an ask button and wait for its turn record. A call that fails on the network is asked
    again, ASK_TRIES times in all; a failed record is dropped from the page and returned, marked
    `network` when the network failed it every time."""
    for attempt in range(ASK_TRIES):
        before = len(turns(page))
        calls_before = watch.started
        page.get_by_role("button", name=button).click()
        wait_turn_count(page, before + 1, watch, game, calls_before)
        record = turns(page)[-1]
        if not record.get("error"):
            return record
        check_quota(record)
        page.evaluate(POP_TURN_JS)
        if not network_failure(record, watch, time.time() - TURN_TIMEOUT_S):
            return record
        watch.retry("call")
    watch.giveups += 1
    record["network"] = True
    return record


def run_unit(page: Page, game: str, watch: Watch, body):
    """Run body(); after a reload on the way wait for the fresh board and run it again."""
    while True:
        try:
            return body()
        except Reloaded:
            wait_board(page, game, watch)


def check_turn_budget(records: list[dict], label: str, failures: list[str]) -> None:
    for record in records:
        if record.get("latencyMs", 0) > TURN_BUDGET_MS:
            failures.append(f"{label}: a turn waited {record['latencyMs']:.0f} ms (> {TURN_BUDGET_MS} ms)")


def play_game(page: Page, game: str, mode: str, guide_requests: int, watch: Watch, labels: dict = LABELS["en"],
              mid_shot=None) -> dict:
    """One full game as the person; in guide mode also `guide_requests` Guide asks. mid_shot() is
    called once, after the second move."""
    records: list[dict] = []
    seen = len(turns(page))
    moves = 0
    guided = 0
    moved_at = 0.0
    deadline = time.time() + 3600
    while not is_over(page, game) and time.time() < deadline:
        wait_in_frame(page, game, lambda: True, watch, "the bench page was not ready")
        target = page.evaluate(LEGAL_JS[game])
        if not target:
            break
        before = count(page, game)
        calls_before = watch.started
        moved_at = time.time()
        page.evaluate(CLICK_JS, target["id"])
        settled = wait_turn(page, game, before, target["after"], watch, calls_before)
        moves += 1
        fresh, seen = settle_turns(page, watch, seen, moved_at)
        records += fresh
        if settled == "over":
            break
        if mode == "guide" and guided < guide_requests and not is_over(page, game):
            records.append(ask_and_wait(page, labels["guide"], watch, game))
            seen = len(turns(page))
            guided += 1
        if mid_shot and moves == 2:
            mid_shot()
    if not is_over(page, game):
        watch.failures.append(f"{watch.label}: the game did not reach an end state in {moves} moves")
    fresh, _ = settle_turns(page, watch, seen, moved_at)
    records += fresh
    return {"moves": moves, "records": records, "guided": guided}


def check_restart(page: Page, game: str, watch: Watch, labels: dict = LABELS["en"]) -> None:
    page.get_by_role("button", name=labels["new"]).click()

    def fresh() -> bool:
        return not is_over(page, game) and count(page, game) == FRESH_COUNT[game]

    try:
        settled = wait_in_frame(page, game, fresh, watch, "the restart button did not give a fresh board")
    except Reloaded:
        return
    if not settled:
        watch.failures.append(f"{watch.label}: the restart button did not give a fresh board")


def check_restart_mines(page: Page, watch: Watch, labels: dict = LABELS["en"], auto: bool = False) -> None:
    """New game gives a fresh board; in "Let Deixis play" the next game starts at once, so there the
    check is that the ended game is in progress again."""
    page.get_by_role("button", name=labels["new"]).click()

    def fresh() -> bool:
        if auto:
            return not page.evaluate(MINES_OVER_JS)
        return page.evaluate(COVERED_JS) == 81

    try:
        settled = wait_in_frame(page, "mines", fresh, watch, "the restart button did not give a fresh board")
    except Reloaded:
        return
    if not settled:
        watch.failures.append(f"{watch.label}: the restart button did not give a fresh board")


def mines_guide(page: Page, watch: Watch, labels: dict = LABELS["en"], mid_shot=None) -> list[dict]:
    """Guidance on Minefield: one revealed cell, then 5 Ask Deixis requests with a reveal between them."""
    page.evaluate(CLEAR_TURNS_JS)
    page.evaluate(CLICK_JS, page.evaluate(REVEAL_JS))
    records = []
    for index in range(5):
        wait_in_frame(page, "mines", lambda: True, watch, "the bench page was not ready")
        if page.evaluate(MINES_OVER_JS):
            break
        records.append(ask_and_wait(page, labels["ask"], watch, "mines"))
        if mid_shot and index == 1:
            mid_shot()
        target = page.evaluate(REVEAL_JS)
        if target and index < 4 and not page.evaluate(MINES_OVER_JS):
            page.evaluate(CLICK_JS, target)
            time.sleep(0.3)
    return records


def end_marker(page: Page, labels: dict) -> str | None:
    texts = page.locator("section span").all_text_contents()
    return next((marker for marker in labels["end"] if marker in texts), None)


def mines_auto(page: Page, watch: Watch, labels: dict = LABELS["en"], mid_shot=None) -> tuple[str, list[dict]]:
    """"Let Deixis play" until its end marker, with the Deixis turns on the way. The turns are not
    cleared here: the game starts on load, and the page is fresh for every unit and after a reload."""
    shot = False
    records: list[dict] = []
    seen = 0
    polled_at = time.time()
    progress_at = time.time()
    calls_at_progress = watch.started
    deadline = time.time() + 7200
    while time.time() < deadline:
        wait_in_frame(page, "mines", lambda: True, watch, "the bench page was not ready")
        fresh, seen = settle_turns(page, watch, seen, polled_at - 1)
        records += fresh
        if fresh:
            progress_at, calls_at_progress = time.time(), watch.started
        if mid_shot and not shot and len(records) >= 3:
            mid_shot()
            shot = True
        end = end_marker(page, labels)
        if end:
            return end, records
        if watch.started == calls_at_progress and time.time() - progress_at >= BOARD_WAIT_S and watch.evidence(critical_only=True):
            reload(page, watch, "no Deixis turn for 10 s")
            raise Reloaded()
        if watch.started == calls_at_progress and time.time() - progress_at >= TURN_TIMEOUT_S:
            raise RuntimeError(f"{watch.label}: the game stalled after {len(records)} Deixis turns")
        polled_at = time.time()
        time.sleep(1)
    raise RuntimeError(f"{watch.label}: the game never reached an end state")


def latency_stats(records: list[dict]) -> tuple[float, float]:
    values = sorted(record.get("latencyMs", 0) for record in records)
    if not values:
        return 0.0, 0.0
    median = statistics.median(values)
    p95 = values[min(len(values) - 1, max(0, round(0.95 * (len(values) - 1))))]
    return median, p95


def score_live(item: dict, answer: object) -> bool | None:
    """The harness rule: point in box, box IoU >= 0.5, drag endpoints in their
    boxes, absent items correct only on not_found."""
    width, height = item["image_size"]
    if item["task"] == "not_found" or item.get("absent"):
        return answer == "not_found"
    if answer is None or answer == "not_found":
        return False
    if item["task"] == "click":
        if not (isinstance(answer, list) and len(answer) == 2):
            return False
        x, y = answer[0] / 1000.0, answer[1] / 1000.0
        x1, y1, x2, y2 = item["target"]
        return x1 / width <= x <= x2 / width and y1 / height <= y <= y2 / height
    if item["task"] == "box":
        if not (isinstance(answer, list) and len(answer) == 4):
            return False
        tx1, ty1, tx2, ty2 = [item["target"][0] / width, item["target"][1] / height, item["target"][2] / width, item["target"][3] / height]
        px1, py1, px2, py2 = [answer[0] / 1000.0, answer[1] / 1000.0, answer[2] / 1000.0, answer[3] / 1000.0]
        ix1, iy1, ix2, iy2 = max(tx1, px1), max(ty1, py1), min(tx2, px2), min(ty2, py2)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_t = (tx2 - tx1) * (ty2 - ty1)
        area_p = (px2 - px1) * (py2 - py1)
        union = area_t + area_p - intersection
        return union > 0 and intersection / union >= 0.5
    if item["task"] == "drag":
        if not (isinstance(answer, dict) and "start" in answer and "end" in answer):
            return False
        for key in ("start", "end"):
            point = answer[key]
            x1, y1, x2, y2 = item[f"drag_{key}"]
            if not (x1 / width <= point[0] / 1000.0 <= x2 / width and y1 / height <= point[1] / 1000.0 <= y2 / height):
                return False
        return True
    return None


def pick_live_items(bench: Path) -> list[dict]:
    """4 items per language: a click, a box, a drag and one whose target is absent (not_found)."""
    present: dict[str, list[dict]] = {lang: [] for lang in LANGS_LIVE}
    for line in (bench / "items-all.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["lang"] in present and not item.get("absent"):
            present[item["lang"]].append(item)
    absent: dict[str, list[dict]] = {lang: [] for lang in LANGS_LIVE}
    for line in (bench / "items-nf.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["lang"] in absent:
            absent[item["lang"]].append(item)
    chosen = []
    for lang in LANGS_LIVE:
        for task in ("click", "box", "drag"):
            item = next((entry for entry in present[lang] if entry["task"] == task), None)
            if item is None:
                raise RuntimeError(f"no {task} item for {lang}")
            chosen.append(item)
        if not absent[lang]:
            raise RuntimeError(f"no absent items for {lang}")
        chosen.append(absent[lang][0])
    return chosen


# Is the answer drawn where it points? Reads the frame canvas at the answer: the white centre of a
# point, the accent edge of a box, the white centre of a drag's start and end.
OVERLAY_JS = """(answer) => {
  const canvas = document.querySelector('section figure canvas');
  const ctx = canvas.getContext('2d');
  const at = (x, y) => Array.from(ctx.getImageData(Math.round(x), Math.round(y), 1, 1).data.slice(0, 3));
  const near = (pixel, colour) => pixel.every((value, index) => Math.abs(value - colour[index]) <= 40);
  const px = (x) => Math.min(canvas.width - 1, (x / 1000) * canvas.width);
  const py = (y) => Math.min(canvas.height - 1, (y / 1000) * canvas.height);
  const white = [255, 255, 255];
  const accent = [180, 83, 9];
  if (answer === null || answer === 'not_found') return null;
  if (Array.isArray(answer) && answer.length === 2) return near(at(px(answer[0]), py(answer[1])), white);
  if (Array.isArray(answer) && answer.length === 4) {
    return near(at((px(answer[0]) + px(answer[2])) / 2, py(answer[1])), accent)
      || near(at(px(answer[0]), (py(answer[1]) + py(answer[3])) / 2), accent);
  }
  return near(at(px(answer.start[0]), py(answer.start[1])), white) && near(at(px(answer.end[0]), py(answer.end[1])), white);
}"""


def data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def live_ask(page: Page, item: dict, bench: Path, watch: Watch) -> dict:
    """One Live item through the file picker."""
    task_label = {"click": "Point", "box": "Box", "drag": "Drag", "not_found": "Point"}[item["task"]]
    page.set_input_files('input[type="file"]', bench / item["image"])
    page.wait_for_selector("section figure canvas")
    page.fill("#live-request", item["instruction"])
    page.get_by_role("button", name=task_label, exact=True).click()
    return ask_and_wait(page, "Ask Deixis", watch)


def run_live(page: Page, base: str, bench: Path, out: Path, watch: Watch, model: str, items: list[dict], tag: str) -> list[dict]:
    """The Live page with `model` picked: every item through the file picker, its answer scored with
    the harness rule, the call checked to go to the screen model, the overlay read off the canvas."""
    watch.label = f"live/{model}/{tag}"
    results = []
    for index, item in enumerate(items):
        where = f"live item {index} ({item['lang']}/{item['task']})"
        try:
            goto(page, f"{base}/#/live", watch)
            record = live_ask(page, item, bench, watch)
        except Exception as exc:  # noqa: BLE001  # per-item failures are recorded, the run goes on
            watch.failures.append(f"{watch.label}: {where}: {exc}")
            continue
        sent = watch.calls[-1]["model"] if watch.calls else None
        if sent != f"{model}-screen":
            watch.failures.append(f"{watch.label}: {where}: the call went to {sent}, not to {model}-screen")
        overlay = None
        if not record.get("error"):
            page.wait_for_timeout(200)
            overlay = page.evaluate(OVERLAY_JS, record.get("answer"))
            if overlay is False:
                watch.failures.append(f"{watch.label}: {where}: the answer {record.get('raw')} is not drawn where it points")
        results.append({
            "model": model,
            "viewport": tag,
            "id": item["id"],
            "lang": item["lang"],
            "task": item["task"],
            "instruction": item["instruction"],
            "answer": record.get("answer"),
            "raw": record.get("raw"),
            "correct": score_live(item, record.get("answer")),
            "overlay": overlay,
            "latencyMs": record.get("latencyMs"),
            "error": record.get("error"),
            "network": bool(record.get("network")),
        })
        if record.get("error") and not record.get("network"):
            watch.failures.append(f"{watch.label}: {where}: {record['error']}")
        page.screenshot(path=out / f"live_{model}_{tag}_{index:02d}_{item['lang']}_{item['task']}.png", full_page=True)
    return results


def run_input_paths(page: Page, base: str, bench: Path, out: Path, watch: Watch, model: str) -> list[dict]:
    """One paste and one drop load a frame and get an answer drawn."""
    watch.label = f"live input paths/{model}"
    png = min((bench / "en-light" / "screens").glob("*.png"))
    results = []
    for name, script, extra in (
        ("paste", PASTE_JS, None),
        ("drop", DROP_JS, "section > div:nth-of-type(2)"),
    ):
        row = {"model": model, "path": name, "ok": False}
        results.append(row)
        try:
            goto(page, f"{base}/#/live", watch)
            page.wait_for_selector("#live-request")
            if name == "paste":
                page.evaluate(script, data_url(png))
            else:
                page.evaluate(script, {"selector": extra, "dataUrl": data_url(png)})
            page.wait_for_selector("section figure canvas")
            page.fill("#live-request", "the save button")
            record = ask_and_wait(page, "Ask Deixis", watch)
            row["raw"], row["network"] = record.get("raw"), bool(record.get("network"))
            if record.get("error"):
                if not record.get("network"):
                    watch.failures.append(f"{watch.label}: live {name}: {record['error']}")
                continue
            page.wait_for_timeout(200)
            if page.evaluate(OVERLAY_JS, record.get("answer")) is False:
                watch.failures.append(f"{watch.label}: live {name}: the answer is not drawn where it points")
                continue
            row["ok"] = True
            page.screenshot(path=out / f"live_{model}_{name}.png", full_page=True)
        except Exception as exc:  # noqa: BLE001  # per-item failures are recorded, the run goes on
            watch.failures.append(f"{watch.label}: live {name}: {exc}")
    return results


def new_page(browser, base: str, model: str | None, viewport: dict, token: str | None, failures: list[str],
             watches: list[Watch], console_errors: bool = False) -> Page:
    """A page in its own context; `viewport` is a size or a whole device profile."""
    context = browser.new_context(**(viewport if "viewport" in viewport else {"viewport": viewport}))
    if model:
        context.add_init_script(f"try {{ localStorage.setItem('deixis-model', '{model}') }} catch (e) {{}}")
    page = context.new_page()
    watches.append(Watch(page, base, token, failures, console_errors))
    return page


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """The Wilson score interval of hits/total at 95%."""
    if not total:
        return None
    rate = hits / total
    denom = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denom
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def miss_reason(record: dict) -> str:
    if record.get("reason"):
        return record["reason"]
    answer = record.get("answer")
    return "notFound" if answer == "not_found" else "unparsed" if answer is None else "miss"


def turn_stats(records: list[dict]) -> dict:
    """Hits over the scored turns: those with an answer from the model (no error, not replayed)."""
    scored = [record for record in records if not record.get("error") and record.get("hit") in (True, False)]
    hits = sum(1 for record in scored if record["hit"])
    median, p95 = latency_stats(records)
    return {"turns": len(scored), "hits": hits, "unscored": len(records) - len(scored),
            "misses": dict(Counter(miss_reason(record) for record in scored if not record["hit"])),
            "hit_rate": round(hits / len(scored), 3) if scored else None,
            "median_ms": round(median), "p95_ms": round(p95)}


def rate_cells(hits: int, total: int) -> str:
    interval = wilson(hits, total)
    if interval is None:
        return "- | -"
    return f"{hits / total * 100:.1f}% | {interval[0] * 100:.1f} to {interval[1] * 100:.1f}"


def build_units(models: list[str], games: list[str], viewports: list[str], langs: list[str], rounds: int) -> list[dict]:
    """Round 0 covers every game x mode x model x viewport in English, then one game of every game
    per other language at phone size, then the further rounds."""
    def matrix(round_index: int) -> list[dict]:
        return [{"game": game, "mode": mode, "model": model, "viewport": viewport, "lang": "en", "round": round_index}
                for viewport in viewports for model in models for game in games
                for mode in (("guide", "auto") if game == "mines" else MODES)]

    units = matrix(0)
    for index, lang in enumerate(lang for lang in langs if lang != "en"):
        model = models[index % len(models)]
        units += [{"game": game, "mode": "auto" if game == "mines" else "against", "model": model,
                   "viewport": "phone" if "phone" in viewports else viewports[0], "lang": lang, "round": 0}
                  for game in games]
    for round_index in range(1, rounds):
        units += matrix(round_index)
    return units


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="the Space URL, for example https://<your-space-host>")
    parser.add_argument("--local", action="store_true", help="start the FAKE_MODEL app and run against it")
    parser.add_argument("--models", default="0.8b,4b", help="comma list: 0.8b,4b")
    parser.add_argument("--games", default="fourrow,sticks,three,mines", help="comma list of games")
    parser.add_argument("--viewports", default="desktop,phone", help="comma list: desktop,phone")
    parser.add_argument("--langs", default="en,tr,de", help="comma list of UI languages; en runs the whole matrix")
    parser.add_argument("--rounds", type=int, help="games per game x mode x model x viewport (default 1 small, 3 full)")
    parser.add_argument("--no-live", action="store_true", help="skip the Live page")
    parser.add_argument("--browser", choices=["chromium", "webkit"], default="chromium")
    parser.add_argument("--budget", choices=["full", "small"], default="full")
    parser.add_argument("--bench", type=Path, default=BENCH)
    args = parser.parse_args()

    server = None
    base = args.url
    if args.local:
        sys.path.insert(0, str(ROOT / "scripts"))
        from space_server import start

        server, base = start()
    if not base:
        parser.error("--url is required unless --local is given")
    base = base.rstrip("/")

    def parts(value: str) -> list[str]:
        return [part.strip() for part in value.split(",") if part.strip()]

    models = [MODEL_IDS.get(part, part) for part in parts(args.models)]
    rounds = args.rounds or (1 if args.budget == "small" else 3)
    units = build_units(models, parts(args.games), parts(args.viewports), parts(args.langs), rounds)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "e2e" / stamp
    out.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN")
    failures: list[str] = []
    watches: list[Watch] = []
    results: dict = {"url": base, "models": models, "budget": args.budget, "rounds": rounds, "browser": args.browser,
                     "token_used": bool(token), "units": [], "live": [], "live_inputs": [], "errors": failures,
                     "stopped": None}
    live_net_retries = 0

    def run_one(browser, unit: dict) -> None:
        game, mode, model, lang = unit["game"], unit["mode"], unit["model"], unit["lang"]
        labels = LABELS[lang]
        name = f"{game}_{mode}_{model}_{unit['viewport']}_{lang}"
        page = new_page(browser, base, model, VIEWPORTS[unit["viewport"]], token, failures, watches, console_errors=True)
        watch = watches[-1]
        watch.label = f"{game}/{mode}/{model}/{unit['viewport']}/{lang} game {unit['round']}"
        errors_before = len(failures)
        first = unit["round"] == 0

        def shot(kind: str) -> None:
            if first:
                page.screenshot(path=out / f"{name}_{kind}.png", full_page=True)

        row = {**unit, "moves": None, "guided": None, "end": None, "records": []}
        try:
            goto(page, f"{base}/#/game/{game}?lang={lang}&mode={mode}", watch)
            wait_board(page, game, watch)
            if game == "mines" and mode == "auto":
                row["end"], row["records"] = run_unit(page, game, watch,
                                                      lambda: mines_auto(page, watch, labels, lambda: shot("mid")))
            elif game == "mines":
                row["records"] = run_unit(page, game, watch, lambda: mines_guide(page, watch, labels, lambda: shot("mid")))
                for record in row["records"]:
                    if record.get("error") and not record.get("network"):
                        failures.append(f"{watch.label}: Deixis turn ({record.get('instruction')}): {record['error']}")
            else:
                played = run_unit(page, game, watch,
                                  lambda: play_game(page, game, mode, 5, watch, labels, lambda: shot("mid")))
                row.update(moves=played["moves"], guided=played["guided"], records=played["records"])
                for record in row["records"]:
                    if mode == "guide" and record.get("error") and not record.get("network"):
                        failures.append(f"{watch.label}: Deixis turn ({record.get('instruction')}): {record['error']}")
            check_turn_budget(row["records"], watch.label, failures)
            shot("end")
            if game == "mines":
                check_restart_mines(page, watch, labels, auto=mode == "auto")
            else:
                check_restart(page, game, watch, labels)
        except QuotaStop:
            raise
        except NetworkGiveUp as exc:
            row["network_abort"] = str(exc)
            row["records"] = row["records"] or turns_or_empty(page)
        except Exception as exc:  # noqa: BLE001  # per-item failures are recorded, the run goes on
            failures.append(f"{watch.label}: {exc}")
            row["records"] = row["records"] or turns_or_empty(page)
        finally:
            failures.extend(f"{watch.label}: console error: {line}" for line in watch.console_errors())
            row.update(turn_stats(row["records"]), errors=len(failures) - errors_before,
                       net_retries=watch.net_retries(), gpu_seconds=round(watch.drain_gpu(), 2))
            results["units"].append(row)
            print(f"{watch.label}: {row['hits']}/{row['turns']} hits, {row['errors']} errors, "
                  f"{row['net_retries']} net retries", flush=True)
            page.context.close()

    try:
        with sync_playwright() as p:
            # WEBKIT_PATH: a WebKit launcher for hosts that lack its system libraries.
            path = os.environ.get("WEBKIT_PATH") if args.browser == "webkit" else None
            browser = getattr(p, args.browser).launch(executable_path=path)
            if args.browser == "webkit":
                # The phone in WebKit is the iPhone 14 profile (Safari on the phone).
                VIEWPORTS["phone"] = p.devices["iPhone 14"]
            for unit in units:
                run_one(browser, unit)

            if not args.no_live:
                # Live, per model: 24 items (click, box, drag and not_found in six languages) through
                # the file picker at desktop size plus one paste and one drop, then 4 items at phone size.
                items = pick_live_items(args.bench)
                for index, model in enumerate(models):
                    page = new_page(browser, base, model, VIEWPORTS["desktop"], token, failures, watches)
                    watch = watches[-1]
                    results["live"] += run_live(page, base, args.bench, out, watch, model, items, "desktop")
                    results["live_inputs"] += run_input_paths(page, base, args.bench, out, watch, model)
                    watch.drain_gpu()
                    live_net_retries += watch.net_retries()
                    page.context.close()

                    page = new_page(browser, base, model, VIEWPORTS["phone"], token, failures, watches)
                    watch = watches[-1]
                    start = (4 * index) % len(items)
                    results["live"] += run_live(page, base, args.bench, out, watch, model, items[start:start + 4], "phone")
                    watch.drain_gpu()
                    live_net_retries += watch.net_retries()
                    page.context.close()
            browser.close()
    except QuotaStop as stop:
        results["stopped"] = f"quota or queue error, run stopped: {stop}"
        failures.append(results["stopped"])
    finally:
        if server:
            server.terminate()
            server.wait(timeout=10)

    console_net: Counter = Counter()
    events: list[dict] = []
    for watch in watches:
        failures.extend(f"{watch.label}: page error: {line}" for line in watch.console_errors())
        console_net.update(watch.console_net)
        events.extend(watch.events)
    network = {
        "goto_retries": sum(watch.retries["goto"] for watch in watches),
        "reload_retries": sum(watch.retries["reload"] for watch in watches),
        "call_retries": sum(watch.retries["call"] for watch in watches),
        "reloads": sum(len(watch.events) for watch in watches),
        "ask_giveups": sum(watch.giveups for watch in watches),
        "units_not_verified": [row["network_abort"] for row in results["units"] if row.get("network_abort")],
        "call_errors": dict(sum((watch.call_errors for watch in watches), Counter())),
        "console_net_lines": dict(console_net),
        "events": events,
    }
    results["network"] = network
    results["live_net_retries"] = live_net_retries
    results["gpu"] = {"seconds": round(sum(watch.gpu_seconds for watch in watches), 1),
                      "answers_read": sum(watch.gpu_calls for watch in watches),
                      "calls": sum(watch.posts for watch in watches)}

    # Token leak scan: the token must not appear in any output.
    if token:
        for path in out.rglob("*"):
            if path.is_file() and token.encode() in path.read_bytes():
                failures.append(f"the HF token leaked into {path}")

    (out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    def pooled(keys: tuple[str, ...], rows: list[dict] | None = None) -> dict[tuple, dict]:
        groups: dict[tuple, dict] = {}
        for row in results["units"] if rows is None else rows:
            group = groups.setdefault(tuple(row[key] for key in keys),
                                      {"games": 0, "turns": 0, "hits": 0, "unscored": 0, "misses": Counter(),
                                       "errors": 0, "net_retries": 0})
            group["games"] += 1
            group["misses"].update(row["misses"])
            for key in ("turns", "hits", "unscored", "errors", "net_retries"):
                group[key] += row[key]
        return groups

    lines = [("| game | mode | model | viewport | lang | games | turns | hits | misses | hit rate | Wilson 95% | "
             "unscored | real errors | net retries |"),
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, group in pooled(("game", "mode", "model", "viewport", "lang")).items():
        misses = ", ".join(f"{count} {reason}" for reason, count in sorted(group["misses"].items())) or "0"
        lines.append(f"| {' | '.join(key)} | {group['games']} | {group['turns']} | {group['hits']} | {misses} | "
                     f"{rate_cells(group['hits'], group['turns'])} | {group['unscored']} | {group['errors']} | "
                     f"{group['net_retries']} |")
    lines += ["", ("All units (EN, TR, DE) against the click evals: the game's rate over all its families and renders, "
                  "and the rate on what the demo sends (its instruction family, the same bench render, "
                  "EN+TR+DE items), with its own Wilson interval."), "",
              ("| game | model | turns | hits | hit rate | Wilson 95% | eval, game | eval, same frame and family | "
              "its Wilson 95% | intervals overlap |"),
              "|---|---|---|---|---|---|---|---|---|---|"]
    english = results["units"]
    for (game, model), group in pooled(("game", "model"), english).items():
        evaluated = EVAL_RATE.get(model, {}).get(game)
        family = EVAL_SAME_FRAME.get(model, {}).get(game)
        live, bench = wilson(group["hits"], group["turns"]), wilson(*family) if family else None
        overlap = "-" if not live or not bench else "yes" if live[0] <= bench[1] and bench[0] <= live[1] else "no"
        lines.append(f"| {game} | {model} | {group['turns']} | {group['hits']} | "
                     f"{rate_cells(group['hits'], group['turns'])} | "
                     f"{f'{evaluated * 100:.1f}%' if evaluated is not None else '-'} | "
                     f"{f'{family[0]}/{family[1]}' if family else '-'} | "
                     f"{f'{bench[0] * 100:.1f} to {bench[1] * 100:.1f}' if bench else '-'} | {overlap} |")
    if results["live"]:
        lines += ["", ("Live page (screen models). Overlay: the answer is drawn where it points, of the answers that "
                      "point somewhere. Correct is the harness rule and measures the model, not the page."), "",
                  "| model | viewport | items | answered | overlay drawn right | correct | given up on the network | real errors |",
                  "|---|---|---|---|---|---|---|---|"]
        for model in models:
            for viewport in ("desktop", "phone"):
                rows = [item for item in results["live"] if item["model"] == model and item["viewport"] == viewport]
                drawn = [item for item in rows if item["overlay"] is not None]
                lines.append(f"| {model}-screen | {viewport} | {len(rows)} | {sum(1 for item in rows if not item['error'])} | "
                             f"{sum(1 for item in drawn if item['overlay'])}/{len(drawn)} | "
                             f"{sum(1 for item in rows if item['correct'])} | {sum(1 for item in rows if item['network'])} | "
                             f"{sum(1 for item in rows if item['error'] and not item['network'])} |")
        lines += ["", "paste and drop: " + ", ".join(f"{row['model']} {row['path']} {'ok' if row['ok'] else 'FAILED'}"
                                                     for row in results["live_inputs"]),
                  f"live net retries: {live_net_retries}"]
    gpu = results["gpu"]
    lines += ["", (f"network retries: goto {network['goto_retries']}, reloads {network['reload_retries']} "
                  f"(of {network['reloads']} made), calls {network['call_retries']}; asks given up on the network "
                  f"{network['ask_giveups']}; units not verified for the network {len(network['units_not_verified'])}; "
                  f"console network lines {sum(console_net.values())}; real errors {len(failures)}"),
              (f"endpoint seconds (sum of gpu_seconds over {gpu['answers_read']} answers read, of {gpu['calls']} "
              f"calls made): {gpu['seconds']}")]
    lines += [f"- not verified: {line}" for line in network["units_not_verified"]]
    if results["stopped"]:
        lines.append(results["stopped"])
    if failures:
        lines += ["", "real errors:"] + [f"- {failure}" for failure in failures]
    table = "\n".join(lines)
    (out / "table.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"outputs in {out}")
    if failures or network["units_not_verified"]:
        return 1
    print("e2e passed")
    return 0


def turns_or_empty(page: Page) -> list[dict]:
    try:
        return turns(page)
    except Exception:  # noqa: BLE001  # unreadable turns are an empty list
        return []


if __name__ == "__main__":
    sys.exit(main())
