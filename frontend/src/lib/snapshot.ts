/**
 * "Look now": the camera is asked for a picture and answers in a few seconds, or not at all
 * when it is asleep. The page reads the camera again and again; this turns each reading into
 * what the picture area shows.
 */

/** After this long the camera is likely asleep: the shimmer stops and the button comes back. */
export const SLOW_MS = 30_000;

export type Look =
  | { phase: 'idle' }
  | { phase: 'asking'; since: number }
  | { phase: 'slow'; since: number }
  | { phase: 'arrived' }
  | { phase: 'failed'; error: string };

export interface CameraLook {
  pending: boolean;
  error: string | null;
  /** When the server asked the camera, if it says. */
  requestedAt: string | null;
}

/** The button was pressed at `now`. */
export function asked(now: number): Look {
  return { phase: 'asking', since: now };
}

export function look(prev: Look, camera: CameraLook, now: number): Look {
  if (camera.pending) {
    const since = camera.requestedAt
      ? Date.parse(camera.requestedAt)
      : 'since' in prev
        ? prev.since
        : now;
    return now - since > SLOW_MS ? { phase: 'slow', since } : { phase: 'asking', since };
  }
  const waiting = prev.phase === 'asking' || prev.phase === 'slow';
  if (camera.error) return { phase: 'failed', error: camera.error };
  if (waiting || prev.phase === 'arrived') return { phase: 'arrived' };
  return { phase: 'idle' };
}
