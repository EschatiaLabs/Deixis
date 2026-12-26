/**
 * The Deixis turn a game has running, at most one. A reset lets go of it at once, so the new game's turn can start
 * while the replaced one is still settling; that one settling later does not free the turn that runs by then.
 */
export class RunningTurn {
  private current: object | null = null;

  get busy(): boolean {
    return this.current !== null;
  }

  /** Mark a turn as running. Call the returned function when that turn has settled. */
  start(): () => void {
    const turn = {};
    this.current = turn;
    return () => {
      if (this.current === turn) this.current = null;
    };
  }

  /** The game was replaced: its turn no longer counts as running. */
  reset(): void {
    this.current = null;
  }
}
