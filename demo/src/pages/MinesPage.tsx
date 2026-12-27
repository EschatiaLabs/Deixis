import { useCallback, useEffect, useRef, useState } from "react";
import { useSlow } from "../app/useSlow";
import { useI18n } from "../app/i18n";
import { setParam, useRoute } from "../app/router";
import { BenchFrame, STAGE_HEIGHT, STAGE_WIDTH, type BenchFrameHandle } from "../components/BenchFrame";
import { EmptyFrame, FrozenFrame, type FrameResult } from "../components/FrozenFrame";
import { GhostButton, PrimaryButton, SegmentedControl } from "../components/controls";
import { RunControl } from "../components/RunControl";
import { ScoreLine } from "../components/ScoreLine";
import { useEngineNote } from "../components/Settings";
import { MinesDriver } from "../games/mines";
import { addToScore, EMPTY_SCORE, type TryScore } from "../model/attempts";
import { useModel } from "../model/provider";
import { recordTurn } from "../model/turnlog";
import { toPixels, type BoxPx } from "../model/hit";
import { boardMarks, notFoundTries, playDeixisTurn, withTimeout, type BoardMark } from "../model/turn";
import { GAME_NAMES } from "./GamePage";

/** guide: the person plays and Deixis points at the next safe cell. auto: Deixis plays every move. */
type MinesMode = "guide" | "auto";

const CAPTURE_TIMEOUT_MS = 10_000;

export function MinesPage() {
  const { t, lang } = useI18n();
  const model = useModel();
  const engineNote = useEngineNote();
  const route = useRoute();
  const mode: MinesMode = route.params.get("mode") === "auto" ? "auto" : "guide";
  const driverRef = useRef<MinesDriver | null>(null);
  if (!driverRef.current) driverRef.current = new MinesDriver();
  const benchRef = useRef<BenchFrameHandle>(null);
  const pendingRef = useRef<{ resolve(id: string | null): void } | null>(null);
  const runningRef = useRef(false);
  // The Deixis turn the game waits for: it runs once Start is on, and again on "Try again" after a pause.
  const owedRef = useRef<MinesMode | null>(null);
  const [paused, setPaused] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  // Bumped by every person move and new game: a hint from before it is void.
  const turnRef = useRef(0);
  const [benchReady, setBenchReady] = useState(false);
  const [inflight, setInflight] = useState(0);
  const [result, setResult] = useState<FrameResult | null>(null);
  const [score, setScore] = useState<TryScore>(EMPTY_SCORE);
  const [marks, setMarks] = useState<BoardMark[]>([]);
  const [markBox, setMarkBox] = useState<BoxPx | null>(null);
  const [notFound, setNotFound] = useState<number[]>([]);
  const [round, setRound] = useState(0);
  // Bumped per new game: starts the first hint or Deixis's run.
  const [gameNo, setGameNo] = useState(0);
  const bump = () => setRound((value) => value + 1);

  const driver = driverRef.current;

  useEffect(() => {
    const timer = setInterval(() => {
      const current = driverRef.current;
      if (!current || current.over()) return;
      current.tick();
      benchRef.current?.sync(current.position());
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => () => model.cancel(), [model.cancel]);

  const newGame = useCallback(() => {
    model.cancel();
    pendingRef.current?.resolve(null);
    pendingRef.current = null;
    runningRef.current = false;
    owedRef.current = null;
    setPaused(false);
    setNotice(null);
    turnRef.current += 1;
    driverRef.current = new MinesDriver();
    benchRef.current?.sync(driverRef.current.position());
    setResult(null);
    setMarks([]);
    setMarkBox(null);
    setNotFound([]);
    setGameNo((value) => value + 1);
    bump();
  }, [model]);

  const switchMode = (next: MinesMode) => {
    if (next === mode) return;
    newGame();
    setScore(EMPTY_SCORE);
    setParam(route, "mode", next);
  };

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

  /** One Deixis turn with up to three tries. auto: it clicks, and the solver's cell is revealed either way. guide: it only points. */
  const deixisTurn = useCallback(
    async (kind: MinesMode): Promise<boolean> => {
      const current = driverRef.current;
      const bench = benchRef.current;
      if (!current || !bench || current.over()) return false;
      const nextAsk = current.ask(lang);
      if (!nextAsk) {
        setMarks([]);
        setMarkBox(null);
        setNotFound([]);
        setNotice(null);
        setPaused(false);
        return false;
      }
      const token = turnRef.current;
      const alive = () => driverRef.current === current && turnRef.current === token;
      setMarks([]);
      setMarkBox(null);
      setNotFound([]);
      setNotice(null);
      setInflight((count) => count + 1);
      runningRef.current = true;
      const started = performance.now();
      let last = { engine: "server" as "browser" | "server", ms: 0 };
      let targetBox: BoxPx | null = null;
      let targetId = "";
      const outcome = await playDeixisTurn<HTMLCanvasElement>({
        capture: () =>
          withTimeout(bench.capture(), CAPTURE_TIMEOUT_MS).catch(() => {
            throw new Error("the frame capture failed");
          }),
        engineAsk: async () => {
          targetId = nextAsk.targetId;
          return nextAsk;
        },
        ask: async (frame, ask, sampling) => {
          const res = await model.ask(frame, ask.instruction, "click", { sampling });
          last = { engine: res.engine, ms: res.ms };
          return res;
        },
        click: async (answer) => {
          const point = toPixels(answer, [STAGE_WIDTH, STAGE_HEIGHT]);
          const elementAt = kind === "auto" ? await clickThrough(bench, point[0], point[1]) : bench.idAt(point[0], point[1]);
          return { point, elementAt };
        },
        onTry: (tries) => {
          if (!alive()) return;
          setMarks(boardMarks(tries));
          setNotFound(notFoundTries(tries));
        },
        cancel: model.cancel,
        applyEngine: async () => {
          // Deixis's click only reached the board handler; the cell it hit is revealed here.
          if (kind === "auto" && targetId) current.personClick(targetId);
          return null;
        },
        alive,
      }).finally(() => {
        setInflight((count) => count - 1);
        runningRef.current = false;
      });
      if (!outcome) {
        // Stopped: the same turn is owed again and runs on the next Start.
        if (alive()) {
          owedRef.current = kind;
          bump();
        }
        return false;
      }
      if (targetId) targetBox = bench.boxes([targetId])[0] ?? null;
      const { frame, ask, hit } = outcome;
      recordTurn({
        page: "mines",
        mode: kind,
        model: model.model,
        instruction: ask?.instruction ?? "",
        raw: outcome.raw,
        answer: outcome.answer,
        hit,
        hitOn: outcome.hitOn,
        tries: outcome.tries.length,
        latencyMs: performance.now() - started,
        ...(ask ? { targetId: ask.targetId, targetBox } : {}),
        ...(frame ? { frameSize: [frame.width, frame.height] as [number, number] } : {}),
        point: outcome.point,
        elementAt: outcome.elementAt,
        ...(outcome.reason ? { reason: outcome.reason } : {}),
        ...(outcome.error ? { error: outcome.error } : {}),
      });
      setScore((value) => addToScore(value, outcome.hitOn));
      if (outcome.paused) {
        owedRef.current = kind;
        setPaused(true);
        setNotice(t(kind === "guide" ? "hint.paused" : "turn.paused"));
      } else if (kind === "auto" && !current.over()) owedRef.current = "auto";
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
          engineNote: outcome.tries.length ? engineNote(last.engine, last.ms) : undefined,
        });
      }
      bench.sync(current.position());
      bump();
      return hit;
    },
    [engineNote, lang, model, t],
  );

  const onAction = useCallback(
    (id: string, kind: "click" | "flag") => {
      const pending = pendingRef.current;
      if (pending) {
        pendingRef.current = null;
        pending.resolve(id);
        return;
      }
      model.touch();
      if (mode === "auto") return;
      const current = driverRef.current;
      if (!current || current.over()) return;
      if (kind === "flag") {
        if (!current.personFlag(id)) return;
      } else if (!current.personClick(id)) return;
      // The person never waits on a hint: a move made while it is out voids it, and the next hint starts.
      turnRef.current += 1;
      model.cancel();
      setMarks([]);
      setMarkBox(null);
      setNotFound([]);
      benchRef.current?.sync(current.position());
      bump();
      setPaused(false);
      setNotice(null);
      owedRef.current = !current.over() ? "guide" : owedRef.current;
      bump();
    },
    [mode, model],
  );

  // Start of a game: Deixis plays (auto) or gives the first hint (guide).
  useEffect(() => {
    if (!benchReady || driverRef.current?.over()) return;
    owedRef.current = mode;
    bump();
  }, [mode, benchReady, gameNo]);

  // An owed Deixis turn runs only while Start is on and the turn is not paused.
  useEffect(() => {
    if (!benchReady || !model.active || paused || runningRef.current || !owedRef.current) return;
    const kind = owedRef.current;
    owedRef.current = null;
    void deixisTurn(kind);
  }, [benchReady, model.active, paused, round, deixisTurn]);

  const tryAgain = () => {
    if (!model.active) model.start();
    setPaused(false);
    setNotice(null);
  };

  const thinking = inflight > 0;
  const waiting = useSlow(thinking);
  const status = driver.over()
    ? mode === "auto"
      ? (driver.position() as { status: string }).status === "won"
        ? t("mines.won")
        : t("mines.lost")
      : t("status.over")
    : thinking
        ? t(waiting ? "status.waiting" : "status.thinking")
        : owedRef.current && !model.active && !paused
          ? t("run.needed")
          : t("status.yourMove");

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,1fr)_330px]">
      <section className="min-w-0">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-display text-3xl font-semibold tracking-[-0.015em] text-ink [font-stretch:118%]">{GAME_NAMES.mines}</h1>
            <RunControl />
          </div>
          <SegmentedControl
            label={GAME_NAMES.mines}
            value={mode}
            onChange={switchMode}
            options={[
              { value: "guide" as MinesMode, label: t("mines.mode.person") },
              { value: "auto" as MinesMode, label: t("mines.mode.deixis") },
            ]}
          />
        </div>
        <BenchFrame
          ref={benchRef}
          game="mines"
          lang={lang}
          initialPosition={driver.position()}
          locked={mode === "auto" && !driver.over()}
          onAction={onAction}
          onReady={() => setBenchReady(true)}
          marks={marks}
          markBox={markBox}
          notFound={notFound}
        />
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <ScoreLine score={score} />
          <div className="flex flex-wrap items-center gap-3">
            {notice && !thinking ? (
              <span className={`text-sm ${notice.includes(t("turn.notFound")) ? "text-amber" : "text-ink"}`}>{notice}</span>
            ) : null}
            {paused && !thinking ? <PrimaryButton onClick={tryAgain}>{t("action.tryAgain")}</PrimaryButton> : null}
            <span className={`text-sm whitespace-nowrap ${thinking ? "text-accent" : "text-muted"}`}>{status}</span>
            <GhostButton onClick={newGame}>{t("action.newGame")}</GhostButton>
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
