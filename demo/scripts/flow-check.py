"""Flow check: the built demo against the Space app with FAKE_MODEL=1 on CPU.

For every game in both modes the script plays 6 moves as the person and
asserts that the board changes after every move, that the engine replies, and
that a Deixis answer is drawn for every turn. In "against" mode Deixis's
answer is the engine's move (a miss falls back to the engine); in "guide" mode
the Guide button asks Deixis after the engine reply. Minefield is checked in
both modes too: guidance once, and "Let Deixis play" to the end. Then the
server restarts with FAKE_FAIL=1 and the same flows must stay playable while
every Deixis call fails. One Live request closes each pass. Prints a table.

The bench page runs in a same-origin iframe; Playwright's frame tracking is
flaky on this box, so the board is driven through contentDocument instead.

Run: python3 demo/scripts/flow-check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright
from space_server import start

ROOT = Path(__file__).resolve().parent.parent
MOVES = 6
GAMES = ["fourrow", "sticks", "three"]
MODES = ["against", "guide"]

BOARD_SEL = {"fourrow": ".board .cell", "sticks": ".stick", "three": ".tcell", "mines": ".mcell.cov"}
COUNT_SEL = {"fourrow": ".disc", "sticks": ".stick", "three": "#tgrid svg", "mines": ".mcell.open"}

READY_JS = """(sel) => {
  const frame = document.querySelector('iframe');
  const doc = frame && frame.contentDocument;
  return Boolean(doc && doc.body && doc.querySelector(sel));
}"""

COUNT_JS = """(sel) => {
  const doc = document.querySelector('iframe').contentDocument;
  return doc.querySelectorAll(sel).length;
}"""

CLICK_JS = """(id) => {
  const doc = document.querySelector('iframe').contentDocument;
  const el = doc.querySelector(`[data-deixis-id="${id}"]`);
  if (!el) throw new Error(`no element ${id}`);
  el.click();
}"""

# Each snippet returns {id, after}: a legal click target and the board count
# expected right after the person's move (before the engine reply).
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
        if (filled < 6 && filled < bestCount) {
          best = c;
          bestCount = filled;
        }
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

REVEAL_JS = """() => {
  const doc = document.querySelector('iframe').contentDocument;
  const cell = doc.querySelector('.mcell.cov');
  return cell ? cell.getAttribute('data-deixis-id') : null;
}"""

MINES_OVER_JS = """() => {
  const doc = document.querySelector('iframe').contentDocument;
  const dot = doc.querySelector('#statuspill .dot');
  return dot ? dot.className.includes('won') || dot.className.includes('lost') : false;
}"""

MINES_END = ("Deixis cleared the board", "Deixis hit a mine")
ERROR_TEXT = "Deixis could not answer"
BASE = ""


def goto(page: Page, url: str) -> None:
    # Full reload so every check starts from a fresh app state. Loopback
    # requests occasionally die with ERR_NETWORK_CHANGED on this box; retry.
    for attempt in range(4):
        try:
            page.goto("about:blank")
            page.goto(url)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1)


def wait_board(page: Page, game: str, timeout: float = 30) -> None:
    deadline = time.time() + timeout
    reloaded = False
    while time.time() < deadline:
        try:
            if page.evaluate(READY_JS, BOARD_SEL[game]):
                return
        except Exception:  # noqa: BLE001, S110  # a failed check means not ready yet; keep polling
            pass
        if not reloaded and time.time() > deadline - timeout / 2:
            reloaded = True
            page.reload()
        time.sleep(0.3)
    raise RuntimeError(f"the {game} board never rendered")


def count(page: Page, game: str) -> int:
    return int(page.evaluate(COUNT_JS, COUNT_SEL[game]))


def is_over(page: Page, game: str) -> bool:
    return bool(page.evaluate(OVER_JS[game]))


def wait_turn(page: Page, game: str, before: int, after_person: int, timeout: float = 30) -> str:
    """Wait for the turn to settle: 'engine' once the engine reply changed the
    board beyond the person's move, 'over' when the person's move ended the game."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        current = count(page, game)
        if current == after_person and is_over(page, game):
            return "over"
        if current != before and current != after_person:
            return "engine"
        time.sleep(0.15)
    raise RuntimeError(f"{game}: the board did not settle after the move (count {before} -> {count(page, game)})")


def score_total(page: Page) -> int:
    values = page.locator("dl dd").all_text_contents()
    return int(values[0]) + int(values[1])


def wait_score(page: Page, total: int, timeout: float = 30) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if score_total(page) >= total:
            return
        time.sleep(0.2)
    raise RuntimeError(f"the score did not reach {total} (stuck at {score_total(page)})")


def new_game(page: Page, game: str) -> None:
    page.get_by_role("button", name="New game").click()
    deadline = time.time() + 8
    while time.time() < deadline:
        if not is_over(page, game):
            return
        time.sleep(0.2)
    raise RuntimeError(f"{game}: the new game did not reset the board")


def error_shown(page: Page, timeout: float = 15) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ERROR_TEXT in page.locator("section span").all_text_contents():
            return True
        time.sleep(0.2)
    return False


def play_moves(page: Page, game: str, mode: str, expect_answers: bool) -> dict:
    goto(page, f"{BASE}/#/game/{game}?mode={mode}")
    wait_board(page, game)
    moves = 0
    while moves < MOVES:
        if is_over(page, game):
            new_game(page, game)
            continue
        before = count(page, game)
        target = page.evaluate(LEGAL_JS[game])
        if not target:
            new_game(page, game)
            continue
        page.evaluate(CLICK_JS, target["id"])
        if wait_turn(page, game, before, target["after"]) == "over":
            # The person's own move ended the game; no engine reply this turn.
            new_game(page, game)
            continue
        if mode == "guide":
            if is_over(page, game):
                # The engine's reply ended the game; there is no turn to guide.
                new_game(page, game)
                continue
            page.get_by_role("button", name="Guide").click()
        moves += 1
        if expect_answers:
            wait_score(page, moves)
        elif moves == 1:
            # Every Deixis call fails; the error state shows on the first turn.
            assert error_shown(page), "no error state shown"
    if expect_answers:
        assert page.locator("aside figure canvas").count() >= 1, "no Deixis frame drawn"
    elif mode == "guide":
        assert score_total(page) == 0, "the score moved while the endpoint failed"
    else:
        # Against mode counts a miss per failed turn and still plays the engine move.
        assert score_total(page) == moves, "the misses were not counted"
    return {"moves": moves, "answers": score_total(page) if expect_answers else 0}


def mines_end_shown(page: Page, timeout: float = 180) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        texts = page.locator("section span").all_text_contents()
        for marker in MINES_END:
            if marker in texts:
                return marker
        time.sleep(0.5)
    raise RuntimeError("mines auto: the game never reached an end state")


def check_mines_guide(page: Page, failing: bool) -> None:
    goto(page, f"{BASE}/#/game/mines")
    wait_board(page, "mines")
    before = count(page, "mines")
    page.evaluate(CLICK_JS, page.evaluate(REVEAL_JS))
    deadline = time.time() + 8
    while count(page, "mines") <= before and time.time() < deadline:
        time.sleep(0.15)
    assert count(page, "mines") > before, "mines: the reveal did not change the board"
    page.get_by_role("button", name="Ask Deixis").click()
    if failing:
        assert error_shown(page), "mines: no error state shown"
        target = page.evaluate(REVEAL_JS)
        if target:
            before = count(page, "mines")
            page.evaluate(CLICK_JS, target)
            deadline = time.time() + 5
            # The board answers a click with a reveal or with the end of the game.
            while count(page, "mines") <= before and not page.evaluate(MINES_OVER_JS) and time.time() < deadline:
                time.sleep(0.2)
            assert count(page, "mines") > before or page.evaluate(MINES_OVER_JS), "mines: the board is stuck after a failed ask"
    else:
        wait_score(page, 1)
        page.wait_for_selector("aside figure canvas", timeout=30000)
        page.wait_for_selector("aside figcaption", timeout=30000)


def check_mines_auto(page: Page, failing: bool) -> dict:
    goto(page, f"{BASE}/#/game/mines?mode=auto")
    wait_board(page, "mines")
    if failing:
        assert error_shown(page, timeout=30), "mines auto: no error state shown"
    marker = mines_end_shown(page)
    turns = score_total(page)
    assert turns > 0, "mines auto: no Deixis turns recorded"
    if failing:
        assert turns >= 1, "mines auto: the misses were not counted"
    page.wait_for_selector("aside figure canvas", timeout=30000)
    return {"turns": turns, "end": marker}


def check_live(page: Page, failing: bool) -> None:
    upload = ROOT / "shots" / "home_1440x900_en.png"
    goto(page, f"{BASE}/#/live")
    page.set_input_files('input[type="file"]', upload)
    page.wait_for_selector("section figure canvas")
    page.fill("#live-request", "the save button")
    page.get_by_role("button", name="Ask Deixis").click()
    if failing:
        page.wait_for_selector(f"text={ERROR_TEXT}", timeout=30000)
    else:
        page.wait_for_selector("section figcaption", timeout=30000)
        caption = page.locator("section figcaption .font-mono").text_content()
        assert caption and caption.strip(), "live: no raw answer shown"


def main() -> int:
    global BASE
    rows: list[tuple[str, str, str]] = []
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()

        process, BASE = start()
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            for game in GAMES:
                for mode in MODES:
                    result = play_moves(page, game, mode, expect_answers=True)
                    rows.append((f"{game}/{mode}", f"{result['moves']} moves, board changed, engine replied", f"{result['answers']} answers drawn"))
            check_mines_guide(page, failing=False)
            rows.append(("mines/guide", "reveal changed the board", "answer drawn"))
            auto = check_mines_auto(page, failing=False)
            rows.append(("mines/auto", f"{auto['turns']} turns to the end", auto["end"]))
            check_live(page, failing=False)
            rows.append(("live/ask", "frame uploaded", "answer drawn"))
            page.close()
        finally:
            process.terminate()
            process.wait(timeout=10)

        process, BASE = start({"FAKE_FAIL": "1"})
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            for game in GAMES:
                for mode in MODES:
                    result = play_moves(page, game, mode, expect_answers=False)
                    rows.append((f"{game}/{mode} FAIL", f"{result['moves']} moves, game stayed playable", "error state shown"))
            check_mines_guide(page, failing=True)
            rows.append(("mines/guide FAIL", "board playable after the failed ask", "error state shown"))
            auto = check_mines_auto(page, failing=True)
            rows.append(("mines/auto FAIL", f"{auto['turns']} misses counted, game ended", auto["end"]))
            check_live(page, failing=True)
            rows.append(("live/ask FAIL", "request failed cleanly", "error state shown"))
            page.close()
        finally:
            process.terminate()
            process.wait(timeout=10)
        browser.close()

    width = max(len(row[0]) for row in rows)
    print(f"| {'check'.ljust(width)} | board | Deixis |")
    print(f"|{'-' * (width + 2)}|{'-' * 46}|{'-' * 24}|")
    for name, board, deixis in rows:
        print(f"| {name.ljust(width)} | {board.ljust(44)} | {deixis.ljust(22)} |")
    console = [line for line in sorted(set(errors)) if "favicon" not in line]
    if console:
        print("console errors:", file=sys.stderr)
        for line in console:
            print(f"  {line}", file=sys.stderr)
        return 1
    print("flow check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
