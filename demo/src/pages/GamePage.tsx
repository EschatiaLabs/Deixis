import { useCallback, useEffect, useRef, useState } from "react";
import { useSlow } from "../app/useSlow";
import { useI18n } from "../app/i18n";
import { setParam, useRoute } from "../app/router";
import { readPref, writePref } from "../app/storage";
import { BenchFrame, type BenchFrameHandle } from "../components/BenchFrame";
import { EmptyFrame, FrozenFrame, type FrameResult } from "../components/FrozenFrame";
import { GhostButton, PrimaryButton, SegmentedControl } from "../components/controls";
import { RunControl } from "../components/RunControl";
import { ScoreLine } from "../components/ScoreLine";
import { useEngineNote } from "../components/Settings";
import { createDriver, type AdversarialGame } from "../games";
import type { Driver, First, Level, Mode } from "../games/driver";
import { addToScore, EMPTY_SCORE, type TryScore } from "../model/attempts";
import { useModel } from "../model/provider";
import { RunningTurn } from "../model/running";
import { recordTurn } from "../model/turnlog";
import type { BoxPx } from "../model/hit";
import { frameBox, stageFor, stagePoint } from "../model/stage";
import { boardMarks, notFoundTries, playDeixisTurn, withTimeout, type BoardMark, type TurnOutcome } from "../model/turn";

/** A frame capture that has not finished by now counts as failed. */
const CAPTURE_TIMEOUT_MS = 10_000;
/** The bot's reply waits this long so the person sees their own move land first. */
const BOT_DELAY_MS = 350;

export const GAME_NAMES: Record<AdversarialGame | "mines", string> = {
  fourrow: "Fourfall",
  sticks: "Stickrows",
  three: "Threefold",
  mines: "Minefield",
};

/** Who starts, remembered per game and mode. */
function storedFirst(game: string, mode: string): First {
  return readPref(`deixis-first-${game}-${mode}`) === "other" ? "other" : "person";
}

function storedLevel(): Level {
  const level = readPref("deixis-level");
  return level === "easy" || level === "hard" ? level : "medium";
}

export function GamePage({ game }: { game: AdversarialGame }) {
  const { t, lang } = useI18n();
  const model = useModel();
  const engineNote = useEngineNote();
  const route = useRoute();
  const mode: Mode = route.params.get("mode") === "guide" ? "guide" : "against";
  const [first, setFirstState] = useState<First>(() => storedFirst(game, mode));
  const [level, setLevelState] = useState<Level>(storedLevel);

  const driverRef = useRef<Driver | null>(null);
  if (!driverRef.current) driverRef.current = createDriver(game, first);
  const benchRef = useRef<BenchFrameHandle>(null);
  // Set while a Deixis click is expected: the next board click resolves it.
  const pendingRef = useRef<{ resolve(id: string | null): void } | null>(null);
  // Bumped by every person move and new game: a guide turn from before it is void.
  const turnRef = useRef(0);
  // True while the opening move (Deixis or the bot starting) is still owed.
  const openingRef = useRef(true);
  // The mode a new game was started for: the route follows one event later, and the opening move waits for it.
  const nextModeRef = useRef<Mode | null>(null);
  // The Deixis turn the game waits for: it runs once Start is on, and again on "Try again" after a pause.
  const owedRef = useRef<Mode | null>(null);
  const runningRef = useRef(new RunningTurn());
  // Five tries failed: the turn waits for "Try again", nobody moves.
  const [paused, setPaused] = useState(false);
  const errorTimer = useRef(0);
  const [benchReady, setBenchReady] = useState(false);
  const [inflight, setInflight] = useState(0);
  const [error, setError] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [result, setResult] = useState<FrameResult | null>(null);
  const [score, setScore] = useState<TryScore>(EMPTY_SCORE);
  const [marks, setMarks] = useState<BoardMark[]>([]);
  const [markBox, setMarkBox] = useState<BoxPx | null>(null);
  const [notFound, setNotFound] = useState<number[]>([]);
  // Guide mode: the move Deixis pointed at, and whether the person then played it.
  const hintRef = useRef<string | null>(null);
  const [followed, setFollowed] = useState<boolean | null>(null);
  const [round, setRound] = useState(0);
  const bump = () => setRound((value) => value + 1);

  useEffect(() => () => model.cancel(), [model.cancel]);

  const showError = () => {
    setError(true);
    window.clearTimeout(errorTimer.current);
    errorTimer.current = window.setTimeout(() => setError(false), 4000);
  };

  const clearMarks = () => {
    setMarks([]);
    setMarkBox(null);
    setNotFound([]);
  };

  const newGame = useCallback(
    (nextFirst: First = first, nextMode: Mode | null = null) => {
      model.cancel();
      pendingRef.current?.resolve(null);
      pendingRef.current = null;
      turnRef.current += 1;
      runningRef.current.reset();
      driverRef.current = createDriver(game, nextFirst);
      openingRef.current = true;
      nextModeRef.current = nextMode;
      owedRef.current = null;
      setPaused(false);
      hintRef.current = null;
      benchRef.current?.sync(driverRef.current.position());
      setResult(null);
      setNotice(null);
      setFollowed(null);
      clearMarks();
      bump();
    },
    [first, game, model],
  );

  const switchMode = (next: Mode) => {
    if (next === mode) return;
    const nextFirst = storedFirst(game, next);
    setFirstState(nextFirst);
    newGame(nextFirst, next);
    setScore(EMPTY_SCORE);
    setParam(route, "mode", next);
  };

  const switchFirst = (next: First) => {
    writePref(`deixis-first-${game}-${mode}`, next);
    setFirstState(next);
    newGame(next);
  };

  const switchLevel = (next: Level) => {
    writePref("deixis-level", next);
    setLevelState(next);
    newGame();
  };

  /** Dispatch the answer point as a real click and wait for the board handler to deliver it. */
  const clickThrough = (bench: BenchFrameHandle, x: number, y: number): Promise<string | null> =>
    new Promise((resolve) => {
      const dispatched = bench.clickAt(x, y);
      if (dispatched === null) {
        resolve(null);
        return;
      }
      pendingRef.current = { resolve };
      window.setTimeout(() => {
        if (pendingRef.current?.resolve === resolve) {
          pendingRef.current = null;
          resolve(null);
        }
      }, 2000);
    });

  /**
   * One Deixis turn, in either mode. Against: Deixis clicks the solver's move, up to three tries, then the solver's move
   * is played. Guide: Deixis points at the person's best move on the board (marks only, no click).
   */
  const deixisTurn = useCallback(
    async (kind: Mode) => {
      const driver = driverRef.current;
      const bench = benchRef.current;
      if (!driver || !bench) return;
      const token = turnRef.current;
      const alive = () => driverRef.current === driver && turnRef.current === token;
      setNotice(null);
      clearMarks();
      setInflight((count) => count + 1);
      const settled = runningRef.current.start();
      const started = performance.now();
      let last = { engine: "server" as "browser" | "server", ms: 0 };
      let targetStage: BoxPx | null = null;
      let outcome: TurnOutcome<HTMLCanvasElement> | null = null;
      try {
        outcome = await playDeixisTurn<HTMLCanvasElement>({
          capture: () =>
            withTimeout(bench.capture(), CAPTURE_TIMEOUT_MS).catch(() => {
              throw new Error("the frame capture failed");
            }),
          engineAsk: () => (kind === "against" ? driver.engineAsk(lang) : driver.guideAsk(lang)),
          ask: async (frame, ask, sampling) => {
            const res = await model.ask(frame, ask.instruction, "click", { sampling });
            last = { engine: res.engine, ms: res.ms };
            return res;
          },
          click: async (answer) => {
            const point = stagePoint(answer, stageFor(game));
            const elementAt = kind === "against" ? await clickThrough(bench, point[0], point[1]) : bench.idAt(point[0], point[1]);
            return { point, elementAt };
          },
          onTry: (tries) => {
            if (!alive()) return;
            setMarks(boardMarks(tries));
            setNotFound(notFoundTries(tries));
          },
          cancel: model.cancel,
          applyEngine: async () => {
            if (kind === "guide") return null;
            return driver.applyEngine();
          },
          alive,
        });
      } finally {
        setInflight((count) => count - 1);
        settled();
      }
      if (!outcome) {
        // Stopped: the same turn is owed again and runs on the next Start.
        if (alive()) {
          owedRef.current = kind;
          bump();
        }
        return;
      }
      const { frame, ask, hit, reason } = outcome;
      if (ask) targetStage = bench.boxes([ask.targetId])[0] ?? null;
      recordTurn({
        page: game,
        mode: kind,
        model: model.model,
        instruction: ask?.instruction ?? "",
        raw: outcome.raw,
        answer: outcome.answer,
        hit,
        hitOn: outcome.hitOn,
        tries: outcome.tries.length,
        latencyMs: performance.now() - started,
        ...(ask ? { targetId: ask.targetId, targetBox: targetStage ? frameBox(targetStage, stageFor(game)) : null } : {}),
        ...(frame ? { frameSize: [frame.width, frame.height] as [number, number] } : {}),
        point: outcome.point,
        elementAt: outcome.elementAt,
        ...(reason ? { reason } : {}),
        ...(outcome.error ? { error: outcome.error } : {}),
      });
      const tried = outcome.tries.length > 0;
      setScore((value) => addToScore(value, outcome.hitOn));
      if (outcome.paused) {
        owedRef.current = kind;
        setPaused(true);
        setNotice(`${t(kind === "guide" ? "hint.paused" : "turn.paused")}${reason && reason !== "miss" ? ` (${t(`turn.${reason}`)})` : ""}`);
      } else if (reason) setNotice(t(`turn.${reason}`));
      if (kind === "guide") hintRef.current = hit ? (ask?.targetId ?? null) : null;
      if (frame && ask) {
        setResult({
          image: frame,
          instruction: ask.instruction,
          raw: outcome.raw,
          answer: outcome.answer,
          hit,
          tries: outcome.tries.map(({ answer, hit: tryHit }) => ({ answer, hit: tryHit })),
          targetBox: null,
          note: hit ? `${t("result.hit")} · ${t("result.try", { n: outcome.hitOn ?? 1 })}` : t("result.miss"),
          engineNote: tried ? engineNote(last.engine, last.ms) : undefined,
        });
      }
      bench.sync(driver.position());
      bump();
    },
    [engineNote, game, lang, model, t],
  );

  /** Guide mode: the bot answers the person's move at once, then Deixis points at the person's next move. */
  const botTurn = useCallback(async () => {
    const driver = driverRef.current;
    if (!driver) return;
    const token = turnRef.current;
    await new Promise((resolve) => window.setTimeout(resolve, BOT_DELAY_MS));
    if (driverRef.current !== driver || turnRef.current !== token) return;
    try {
      await driver.botMove(level);
    } catch {
      showError();
      return;
    }
    if (driverRef.current !== driver || turnRef.current !== token) return;
    benchRef.current?.sync(driver.position());
    if (!driver.over()) owedRef.current = "guide";
    bump();
  }, [level]);

  // The opening move once the board is up: Deixis or the bot when they start, Deixis's first hint otherwise.
  useEffect(() => {
    if (!benchReady || !openingRef.current) return;
    if (nextModeRef.current && nextModeRef.current !== mode) return;
    nextModeRef.current = null;
    openingRef.current = false;
    if (mode === "against") {
      if (first === "other") owedRef.current = "against";
    } else if (first === "other") void botTurn();
    else owedRef.current = "guide";
    bump();
  }, [benchReady, round, mode, first, botTurn]);

  // An owed Deixis turn runs only while Start is on and the turn is not paused.
  useEffect(() => {
    if (!benchReady || !model.active || paused || runningRef.current.busy || !owedRef.current) return;
    const kind = owedRef.current;
    owedRef.current = null;
    void deixisTurn(kind);
  }, [benchReady, model.active, paused, round, deixisTurn]);

  const tryAgain = () => {
    if (!model.active) model.start();
    setPaused(false);
    setNotice(null);
  };

  const onAction = useCallback(
    (id: string, kind: "click" | "flag") => {
      if (kind !== "click") return;
      const pending = pendingRef.current;
      if (pending) {
        pendingRef.current = null;
        pending.resolve(id);
        return;
      }
      model.touch();
      const driver = driverRef.current;
      if (!driver || !driver.personTurn()) return;
      if (!driver.personClick(id)) return;
      if (mode === "guide") {
        owedRef.current = null;
        setPaused(false);
        // The person never waits on the hint: a move made while it is out voids it.
        turnRef.current += 1;
        model.cancel();
        setFollowed(hintRef.current === null ? null : hintRef.current === id);
        hintRef.current = null;
      }
      clearMarks();
      setNotice(null);
      benchRef.current?.sync(driver.position());
      bump();
      if (driver.over()) return;
      if (mode === "against") {
        owedRef.current = "against";
        bump();
      } else void botTurn();
    },
    [botTurn, mode, model],
  );

  const driver = driverRef.current;
  const thinking = inflight > 0;
  const waiting = useSlow(thinking);
  const locked = mode === "against" && (thinking || !driver.personTurn()) && !driver.over();
  const deixisOwed = !driver.over() && (mode === "against" ? !driver.personTurn() : owedRef.current !== null);
  const status = thinking
    ? t(waiting ? "status.waiting" : "status.thinking")
    : driver.over()
      ? t("status.over")
      : error
        ? t("status.error")
        : deixisOwed && !model.active && !paused
          ? t("run.needed")
          : t("status.yourMove");

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,1fr)_330px]">
      <section className="min-w-0">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-display text-3xl font-semibold tracking-[-0.015em] text-ink [font-stretch:118%]">{GAME_NAMES[game]}</h1>
            <RunControl />
          </div>
          <SegmentedControl
            label={GAME_NAMES[game]}
            value={mode}
            onChange={switchMode}
            options={[
              { value: "against" as Mode, label: t("mode.against") },
              { value: "guide" as Mode, label: t("mode.guide") },
            ]}
          />
        </div>
        <div className="mb-4 flex flex-wrap items-center gap-2">
          <SegmentedControl
            label={t("first.label")}
            value={first}
            onChange={switchFirst}
            options={[
              { value: "person" as First, label: t("first.person") },
              { value: "other" as First, label: t(mode === "against" ? "first.deixis" : "first.bot") },
            ]}
          />
          {mode === "guide" ? (
            <SegmentedControl
              label={t("level.label")}
              value={level}
              onChange={switchLevel}
              options={(["easy", "medium", "hard"] as Level[]).map((value) => ({ value, label: t(`level.${value}`) }))}
            />
          ) : null}
        </div>
        <BenchFrame
          ref={benchRef}
          game={game}
          lang={lang}
          initialPosition={driver.position()}
          locked={locked}
          onAction={onAction}
          onReady={() => setBenchReady(true)}
          marks={marks}
          markBox={markBox}
          notFound={notFound}
        />
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <ScoreLine score={score} />
          <div className="flex flex-wrap items-center gap-3">
            <p role="status" className="text-sm">
              {followed !== null && mode === "guide" ? (
                <span className={followed ? "text-ink" : "text-muted"}>{t(followed ? "hint.followed" : "hint.own")} · </span>
              ) : null}
              {notice && !thinking ? <span className={notice.includes(t("turn.notFound")) ? "text-amber" : "text-ink"}>{notice} · </span> : null}
              {paused && !thinking ? (
                <span className="mr-2 inline-block align-middle">
                  <PrimaryButton onClick={tryAgain}>{t("action.tryAgain")}</PrimaryButton>
                </span>
              ) : null}
              <span className={`whitespace-nowrap ${thinking ? "text-accent" : error ? "text-ink" : "text-muted"}`}>{status}</span>
            </p>
            <GhostButton onClick={() => newGame()}>{t("action.newGame")}</GhostButton>
          </div>
        </div>
      </section>
      <aside>
        {result ? (
          <FrozenFrame result={result} />
        ) : (
          <EmptyFrame label={t("frame.empty")} />
        )}
      </aside>
    </div>
  );
}
