<!--
  A picture to draw on: the corners of an area, or a box by two opposite corners. Click, tap or
  drag; or focus it and move the pointer with the arrow keys and place corners with Enter. The
  surface is one button, so it is reached and announced like any other control.
-->
<script lang="ts">
  import { announce } from '#lib/announce.svelte.js';
  import {
    described,
    finish,
    newPen,
    place,
    pointerAt,
    press,
    preview,
    undo,
    type Mode,
    type Point,
    type Step,
  } from '#lib/drawing.js';

  interface Shape {
    points: Point[];
    tone: 'ignore' | 'parking' | 'box';
    label: string;
  }

  let {
    mode,
    src,
    alt,
    label,
    shapes = [],
    ondone,
  }: {
    mode: Mode;
    src: string;
    alt: string;
    /** What is being drawn, as a screen reader names the surface. */
    label: string;
    shapes?: Shape[];
    ondone: (points: Point[]) => void;
  } = $props();

  const id = $props.id();
  const TONE = {
    ignore: 'fill-danger-soft stroke-danger',
    parking: 'fill-success-soft stroke-success',
    box: 'fill-accent-soft stroke-accent',
  };

  let pen = $state.raw(newPen());
  let focused = $state(false);
  let ratio = $state(16 / 9);
  const drawing = $derived(preview(pen, mode));
  const at = (p: Point) => `left:${p[0] * 100}%;top:${p[1] * 100}%`;
  const list = (points: Point[]) => points.map((p) => p.join(',')).join(' ');

  function take(step: Step, say = true) {
    const added = step.pen.points.length > pen.points.length;
    const removed = step.pen.points.length < pen.points.length;
    pen = step.pen;
    if (step.done) {
      announce(mode === 'box' ? 'Box drawn' : 'Area drawn');
      ondone(step.done);
    } else if (added) {
      announce(`Corner ${pen.points.length} at ${described(pen.cursor)}`);
    } else if (removed) {
      announce(pen.points.length ? `${pen.points.length} corners left` : 'Cleared');
    } else if (say) {
      announce(described(pen.cursor));
    }
  }

  function onkeydown(e: KeyboardEvent) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const step = press(pen, e.key, e.shiftKey, mode);
    if (!step.handled) return;
    e.preventDefault();
    take(step);
  }

  // A screen reader presses the button with a click that no pointer made.
  function onclick(e: MouseEvent) {
    if (e.detail === 0) take(place(pen, pen.cursor, mode));
  }

  // Firefox presses a button when Space is released.
  function onkeyup(e: KeyboardEvent) {
    if (e.key === ' ') e.preventDefault();
  }

  const where = (e: PointerEvent) =>
    pointerAt(e.clientX, e.clientY, (e.currentTarget as HTMLElement).getBoundingClientRect());

  function onpointerdown(e: PointerEvent) {
    if (e.button !== 0) return;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    take(place(pen, where(e), mode), false);
  }

  function onpointermove(e: PointerEvent) {
    pen = { points: pen.points, cursor: where(e) };
  }

  // A drag draws a box in one go; a click that did not move leaves the first corner waiting.
  function onpointerup(e: PointerEvent) {
    if (mode === 'box' && pen.points.length) take(place(pen, where(e), mode), false);
  }
</script>

<div class="grid gap-2">
  <button
    type="button"
    aria-label={label}
    aria-describedby="{id}-help"
    class="relative mx-auto block w-full cursor-crosshair touch-none overflow-hidden rounded-control border border-line-strong bg-scrim select-none"
    style="max-width:calc(65dvh * {ratio})"
    onfocus={() => (focused = true)}
    onblur={() => (focused = false)}
    {onclick}
    {onkeydown}
    {onkeyup}
    {onpointerdown}
    {onpointermove}
    {onpointerup}
  >
    <img
      {src}
      {alt}
      draggable="false"
      class="block w-full"
      onload={(e) => {
        const img = e.currentTarget as HTMLImageElement;
        ratio = img.naturalWidth / img.naturalHeight;
      }}
    />
    <svg
      viewBox="0 0 1 1"
      preserveAspectRatio="none"
      class="pointer-events-none absolute inset-0 size-full"
      aria-hidden="true"
    >
      {#each shapes as shape (shape.label)}
        <polygon
          points={list(shape.points)}
          class="stroke-2 {TONE[shape.tone]}"
          vector-effect="non-scaling-stroke"
        />
      {/each}
      {#if drawing.length}
        <polygon
          points={list(drawing)}
          class="fill-accent-soft stroke-accent stroke-2"
          vector-effect="non-scaling-stroke"
        />
      {/if}
    </svg>
    {#each shapes as shape (shape.label)}
      <span
        class="pointer-events-none absolute rounded-chip bg-scrim/75 px-1 text-caption text-on-scrim"
        style={at(shape.points[0])}
        aria-hidden="true"
      >
        {shape.label}
      </span>
    {/each}
    {#each pen.points as p, i (i)}
      <span
        class="pointer-events-none absolute size-2.5 -translate-1/2 rounded-full border border-scrim bg-accent"
        style={at(p)}
        aria-hidden="true"
      ></span>
    {/each}
    {#if focused}
      <span
        class="pointer-events-none absolute size-5 -translate-1/2 rounded-full border-2 border-on-scrim shadow-[0_0_0_2px_var(--color-scrim)]"
        style={at(pen.cursor)}
        aria-hidden="true"
      ></span>
    {/if}
  </button>
  <p id="{id}-help" class="text-meta text-fg-2">
    {mode === 'box'
      ? 'Drag across the picture, or click one corner and then the opposite corner.'
      : 'Click each corner of the area, then click the first corner again.'}
    Keyboard: the arrow keys move the pointer (with Shift, in larger steps), Enter places a corner, Backspace
    takes one back and Escape starts again.
  </p>
  {#if mode === 'polygon'}
    <div class="flex flex-wrap gap-2">
      <button
        type="button"
        class="btn-sm"
        disabled={pen.points.length < 3}
        onclick={() => take(finish(pen))}
      >
        Finish area
      </button>
      <button
        type="button"
        class="btn-sm"
        disabled={!pen.points.length}
        onclick={() => take({ pen: undo(pen) })}
      >
        Undo corner
      </button>
    </div>
  {/if}
</div>
