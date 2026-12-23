/** Shapes drawn on a picture, by pointer or keys. Places are fractions of the picture, 0 to 1. */
export type Point = [number, number];
export type Mode = 'polygon' | 'box';
/** The corners placed so far, and where the next one would go. */
export interface Pen {
  points: Point[];
  cursor: Point;
}
export interface Step {
  pen: Pen;
  /** The finished shape: an area's corners, or a box's top left and bottom right. */
  done?: Point[];
}

/** As the server allows. */
export const MAX_CORNERS = 20;
const KEY_STEP = 0.01;
const KEY_LEAP = 0.1;
const SNAP = 0.02; // closer corners than this are one corner
const MIN_SIDE = 0.02;

const round = (n: number) => Math.round(n * 10_000) / 10_000;
const within = (n: number) => round(Math.min(1, Math.max(0, n)));
const near = (a: Point, b: Point) => Math.abs(a[0] - b[0]) < SNAP && Math.abs(a[1] - b[1]) < SNAP;

export function newPen(): Pen {
  return { points: [], cursor: [0.5, 0.5] };
}

/** A corner is wanted here. An area closes on its first corner, a box on its second. */
export function place(pen: Pen, at: Point, mode: Mode): Step {
  const cursor: Point = [within(at[0]), within(at[1])];
  const { points } = pen;
  if (mode === 'box') {
    const first = points[0];
    if (!first) return { pen: { points: [cursor], cursor } };
    const flat = [0, 1].some((i) => Math.abs(cursor[i] - first[i]) < MIN_SIDE);
    if (flat) return { pen: { points, cursor } };
    const corner = (pick: (...n: number[]) => number): Point => [
      pick(first[0], cursor[0]),
      pick(first[1], cursor[1]),
    ];
    return { pen: { points: [], cursor }, done: [corner(Math.min), corner(Math.max)] };
  }
  if (points.length >= 3 && near(cursor, points[0])) {
    return { pen: { points: [], cursor }, done: points };
  }
  const taken = points.length >= MAX_CORNERS || points.some((p) => near(cursor, p));
  return { pen: { points: taken ? points : [...points, cursor], cursor } };
}

/** Closes an area where it stands. */
export function finish(pen: Pen): Step {
  if (pen.points.length < 3) return { pen };
  return { pen: { points: [], cursor: pen.cursor }, done: pen.points };
}

export function undo(pen: Pen): Pen {
  return { points: pen.points.slice(0, -1), cursor: pen.cursor };
}

const ARROWS: Record<string, [number, number]> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};

/** What a key does. `handled` false leaves the key to the page, so Escape still closes a dialog. */
export function press(
  pen: Pen,
  key: string,
  shift: boolean,
  mode: Mode
): Step & { handled: boolean } {
  const arrow = ARROWS[key];
  if (arrow) {
    const by = shift ? KEY_LEAP : KEY_STEP;
    const cursor: Point = [
      within(pen.cursor[0] + arrow[0] * by),
      within(pen.cursor[1] + arrow[1] * by),
    ];
    return { pen: { points: pen.points, cursor }, handled: true };
  }
  if (key === 'Enter' || key === ' ') return { ...place(pen, pen.cursor, mode), handled: true };
  if (key === 'Backspace' || key === 'Delete') return { pen: undo(pen), handled: true };
  if (key === 'Escape' && pen.points.length) {
    return { pen: { points: [], cursor: pen.cursor }, handled: true };
  }
  return { pen, handled: false };
}

/** The four corners between two opposite ones. */
export function rectangle([ax, ay]: Point, [bx, by]: Point): Point[] {
  return [
    [ax, ay],
    [bx, ay],
    [bx, by],
    [ax, by],
  ];
}

/** The shape as it would be with the next corner at the cursor. */
export function preview(pen: Pen, mode: Mode): Point[] {
  if (!pen.points.length) return [];
  return mode === 'box' ? rectangle(pen.points[0], pen.cursor) : [...pen.points, pen.cursor];
}

export function toBox([[left, top], [right, bottom]]: Point[]) {
  return { x: left, y: top, w: round(right - left), h: round(bottom - top) };
}

export function pointerAt(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number }
): Point {
  return [within((clientX - rect.left) / rect.width), within((clientY - rect.top) / rect.height)];
}

export function described([x, y]: Point): string {
  return `${Math.round(x * 100)}% across, ${Math.round(y * 100)}% down`;
}
