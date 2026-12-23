import { describe, expect, it } from 'vitest';
import {
  MAX_CORNERS,
  described,
  finish,
  newPen,
  pointerAt,
  press,
  place,
  preview,
  rectangle,
  toBox,
  undo,
  type Mode,
  type Pen,
  type Point,
} from './drawing';

/** Clicks these places one after the other. */
function click(mode: Mode, ...at: Point[]) {
  let pen = newPen();
  let done: Point[] | undefined;
  for (const p of at) ({ pen, done } = place(pen, p, mode));
  return { pen, done };
}

/** Presses these keys one after the other. */
function type(mode: Mode, pen: Pen, ...keys: string[]) {
  let done: Point[] | undefined;
  for (const key of keys) {
    const step = press(pen, key, false, mode);
    pen = step.pen;
    done = step.done ?? done;
  }
  return { pen, done };
}

describe('an area', () => {
  it('is closed by clicking its first corner again', () => {
    const open = click('polygon', [0.1, 0.1], [0.9, 0.1], [0.9, 0.9]);
    expect(open.done).toBeUndefined();
    const closed = place(open.pen, [0.11, 0.09], 'polygon');
    expect(closed.done).toEqual([
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
    ]);
    expect(closed.pen.points).toEqual([]);
  });

  it('is closed with the button only from three corners', () => {
    const two = click('polygon', [0.1, 0.1], [0.9, 0.1]).pen;
    expect(finish(two).done).toBeUndefined();
    expect(finish(two).pen).toEqual(two);
    const three = place(two, [0.5, 0.8], 'polygon').pen;
    expect(finish(three).done).toHaveLength(3);
  });

  it('ignores a second click on the same spot and stops at the most corners', () => {
    expect(click('polygon', [0.5, 0.5], [0.5, 0.5]).pen.points).toHaveLength(1);
    const many = Array.from({ length: MAX_CORNERS + 3 }, (_, i): Point => [
      (i % 10) / 10,
      Math.floor(i / 10) / 5,
    ]);
    expect(click('polygon', ...many).pen.points).toHaveLength(MAX_CORNERS);
  });

  it('stays inside the picture', () => {
    expect(click('polygon', [-0.2, 1.4]).pen.points).toEqual([[0, 1]]);
  });

  it('loses its last corner on undo', () => {
    const pen = click('polygon', [0.1, 0.1], [0.9, 0.1]).pen;
    expect(undo(pen).points).toEqual([[0.1, 0.1]]);
    expect(undo(newPen()).points).toEqual([]);
  });
});

describe('a box', () => {
  it('is two opposite corners, in any order', () => {
    const { done } = click('box', [0.8, 0.7], [0.2, 0.1]);
    expect(done).toEqual([
      [0.2, 0.1],
      [0.8, 0.7],
    ]);
    expect(toBox(done!)).toEqual({ x: 0.2, y: 0.1, w: 0.6, h: 0.6 });
  });

  it('is not made from a click that did not move', () => {
    const { pen, done } = click('box', [0.5, 0.5], [0.505, 0.9]);
    expect(done).toBeUndefined();
    expect(pen.points).toEqual([[0.5, 0.5]]);
  });

  it('has four corners between two opposite ones', () => {
    expect(rectangle([0.1, 0.2], [0.3, 0.4])).toEqual([
      [0.1, 0.2],
      [0.3, 0.2],
      [0.3, 0.4],
      [0.1, 0.4],
    ]);
  });

  it('is previewed from its corner to the pointer', () => {
    const pen = { points: [[0.2, 0.2] as Point], cursor: [0.6, 0.5] as Point };
    expect(preview(pen, 'box')).toEqual([
      [0.2, 0.2],
      [0.6, 0.2],
      [0.6, 0.5],
      [0.2, 0.5],
    ]);
    expect(preview(pen, 'polygon')).toEqual([
      [0.2, 0.2],
      [0.6, 0.5],
    ]);
    expect(preview(newPen(), 'box')).toEqual([]);
  });
});

describe('the keyboard', () => {
  it('moves the pointer with the arrows, faster with Shift', () => {
    const moved = type('box', newPen(), 'ArrowRight', 'ArrowDown', 'ArrowDown').pen;
    expect(moved.cursor).toEqual([0.51, 0.52]);
    expect(press(newPen(), 'ArrowLeft', true, 'box').pen.cursor).toEqual([0.4, 0.5]);
    expect(press(newPen(), 'ArrowUp', true, 'box').pen.cursor).toEqual([0.5, 0.4]);
  });

  it('draws a box with Enter', () => {
    const first = type('box', newPen(), 'Enter').pen;
    const { done } = type(
      'box',
      { ...first, cursor: first.cursor },
      ...Array<string>(10).fill('ArrowRight'),
      ...Array<string>(10).fill('ArrowDown'),
      ' '
    );
    expect(done).toEqual([
      [0.5, 0.5],
      [0.6, 0.6],
    ]);
  });

  it('takes back a corner with Backspace and all of them with Escape', () => {
    const pen = click('polygon', [0.1, 0.1], [0.9, 0.1]).pen;
    expect(press(pen, 'Backspace', false, 'polygon').pen.points).toHaveLength(1);
    const cleared = press(pen, 'Escape', false, 'polygon');
    expect(cleared.pen.points).toEqual([]);
    expect(cleared.handled).toBe(true);
  });

  it('leaves Escape and other keys alone when there is nothing to take back', () => {
    expect(press(newPen(), 'Escape', false, 'box').handled).toBe(false);
    expect(press(newPen(), 'Tab', false, 'box').handled).toBe(false);
    expect(press(newPen(), 'Enter', false, 'box').handled).toBe(true);
  });
});

describe('places', () => {
  it('turns a pointer position into fractions of the picture', () => {
    const rect = { left: 100, top: 50, width: 400, height: 200 };
    expect(pointerAt(300, 100, rect)).toEqual([0.5, 0.25]);
    expect(pointerAt(0, 999, rect)).toEqual([0, 1]);
  });

  it('are said in words', () => {
    expect(described([0.4, 0.126])).toBe('40% across, 13% down');
  });
});
