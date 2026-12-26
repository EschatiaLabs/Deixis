import type { FrameTry } from "../components/FrozenFrame";
import type { Task } from "./parser";

interface RequestKey<F> {
  frame: F;
  instruction: string;
  task: Task;
}

function sameRequest<F>(a: RequestKey<F>, b: RequestKey<F>): boolean {
  return a.frame === b.frame && a.instruction === b.instruction && a.task === b.task;
}

/** Free Live-page retries belong to one frame, instruction and task. */
export function createFreeRetryHistory<F>() {
  let version = 0;
  let history: { key: RequestKey<F>; tries: FrameTry[] } | null = null;

  return {
    reset() {
      version += 1;
      history = null;
    },
    begin(key: RequestKey<F>, retry: boolean): ((answer: FrameTry) => FrameTry[] | null) | null {
      if (retry && (!history || !sameRequest(history.key, key))) return null;
      const previous = retry ? history!.tries : [];
      const started = ++version;
      return (answer) => {
        // Edits or a newer request may have invalidated this answer in flight.
        if (started !== version) return null;
        const tries = [...previous, answer];
        history = { key, tries };
        return tries;
      };
    },
  };
}
