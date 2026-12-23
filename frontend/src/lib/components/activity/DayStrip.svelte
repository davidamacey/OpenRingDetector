<!--
  A day as a video scrubber: one lane per kind, each clip a mark at its time, each stay a band.
  Marks closer than 6 px merge into one with a count. Hover or focus shows the clip's picture;
  on touch the first tap shows it and the second opens the clip. Keyboard: Tab to a lane, arrow
  keys between its marks, Enter opens.
-->
<script lang="ts" module>
  import type { Tone } from '#lib/activity.js';

  export const TONE_BG: Record<Tone, string> = {
    'series-1': 'bg-series-1',
    'series-2': 'bg-series-2',
    'series-3': 'bg-series-3',
    'series-4': 'bg-series-4',
    danger: 'bg-danger',
    muted: 'bg-fg-3',
  };
</script>

<script lang="ts">
  import { media } from '#lib/api/client.js';
  import {
    fraction,
    groupMarks,
    hourTicks,
    MERGE_PX,
    MERGE_TOUCH_PX,
    leadTone,
    step,
    tickLabel,
    type Group,
    type StripBand,
    type StripLane,
    type StripMark,
  } from '#lib/activity.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import Icon from '../ui/Icon.svelte';

  let {
    start,
    end,
    lanes,
    marks,
    bands = [],
    compact = false,
    axis = true,
    label,
  }: {
    start: string;
    end: string;
    lanes: StripLane[];
    marks: StripMark[];
    bands?: StripBand[];
    /** One lane, no lane labels: every mark and band on it. */
    compact?: boolean;
    /** Hour labels above the lanes. */
    axis?: boolean;
    /** What the bar shows, for screen readers. */
    label: string;
  } = $props();

  let width = $state(0);
  let coarse = $state(false);
  $effect(() => {
    const query = matchMedia('(pointer: coarse)');
    coarse = query.matches;
    const change = () => (coarse = query.matches);
    query.addEventListener('change', change);
    return () => query.removeEventListener('change', change);
  });
  const rows = $derived(compact ? [{ key: '', label, tone: 'muted' as Tone }] : lanes);
  const every = $derived(compact || width < 480 ? 6 : 3);
  const ticks = $derived(hourTicks(start, end, every, (t) => house.clock.time(t)));
  const grouped = $derived(
    width
      ? rows.map((r) =>
          groupMarks(
            compact ? marks : marks.filter((m) => m.lane === r.key),
            start,
            end,
            width,
            coarse ? MERGE_TOUCH_PX : MERGE_PX
          )
        )
      : rows.map(() => [] as Group<StripMark>[])
  );
  const now = $derived.by(() => {
    const t = Date.now();
    return t > Date.parse(start) && t < Date.parse(end) ? fraction(new Date(t), start, end) : null;
  });

  // The mark whose picture shows: a lane and its index there.
  let tip = $state<{ lane: number; index: number; pinned: boolean }>();
  // The keyboard's place in each lane.
  let cursor = $state<number[]>([]);
  let pointer = '';
  let box = $state<HTMLElement>();

  function percent(at: string | null): number {
    return fraction(at ?? new Date(), start, end) * 100;
  }

  function describe(g: Group<StripMark>): string {
    const first = g.marks[0];
    const more = g.marks.length - 1;
    return `${house.clock.time(first.at)}, ${first.headline}${more ? `, and ${more} more` : ''}`;
  }

  function onkeydown(e: KeyboardEvent, lane: number) {
    const to = step(cursor[lane] ?? 0, grouped[lane].length, e.key);
    if (to === null) return;
    e.preventDefault();
    cursor[lane] = to;
    (e.currentTarget as HTMLElement).querySelectorAll<HTMLElement>('[data-mark]')[to]?.focus();
  }

  /** On touch, the first tap shows the picture and the second opens the clip. */
  function onclick(e: MouseEvent, lane: number, index: number) {
    if (pointer !== 'touch') return;
    if (tip?.lane === lane && tip.index === index && tip.pinned) return;
    e.preventDefault();
    tip = { lane, index, pinned: true };
  }
</script>

<svelte:window
  onpointerdown={(e) => {
    pointer = e.pointerType;
    if (tip?.pinned && !box?.contains(e.target as Node)) tip = undefined;
  }}
/>

<div
  bind:this={box}
  role="group"
  aria-label={label}
  class="grid gap-x-3 {compact ? 'grid-cols-1' : 'grid-cols-[4.5rem_minmax(0,1fr)]'}"
>
  {#if axis}
    {#if !compact}<div></div>{/if}
    <div class="relative mb-1 h-4 text-caption text-fg-3 tabular-nums" aria-hidden="true">
      {#each ticks as t, i (i)}
        <span
          class="absolute top-0 whitespace-nowrap {i === 0
            ? ''
            : i === ticks.length - 1
              ? '-translate-x-full'
              : '-translate-x-1/2'}"
          style:left="{t.at * 100}%"
        >
          {tickLabel(t.hour)}
        </span>
      {/each}
    </div>
  {/if}

  {#each rows as row, li (row.key)}
    {#if !compact}
      <div class="flex items-center gap-1.5 text-meta text-fg-2">
        {#if row.tone === 'danger'}
          <Icon name="triangle-alert" size={12} class="shrink-0 text-danger-text" />
        {:else}
          <span class="size-2 shrink-0 rounded-full {TONE_BG[row.tone]}"></span>
        {/if}
        <span class="truncate">{row.label}</span>
      </div>
    {/if}
    <div
      role="toolbar"
      tabindex="-1"
      aria-label="{row.label}, {grouped[li].reduce((n, g) => n + g.marks.length, 0)} clips"
      class="relative {compact ? 'h-9' : 'h-8'} pointer-coarse:h-11"
      onkeydown={(e) => onkeydown(e, li)}
      bind:clientWidth={
        null,
        (w) => {
          if (li === 0) width = w ?? 0;
        }
      }
    >
      <!-- Hour lines and the lane's line. -->
      <div class="absolute inset-x-0 top-1/2 h-px bg-line-strong" aria-hidden="true"></div>
      {#each ticks as t, i (i)}
        <div
          class="absolute inset-y-1 w-px bg-line"
          style:left="{t.at * 100}%"
          aria-hidden="true"
        ></div>
      {/each}
      {#if now !== null}
        <div
          class="absolute inset-y-0 w-0.5 rounded-full bg-accent"
          style:left="{now * 100}%"
          aria-hidden="true"
        ></div>
      {/if}

      {#each bands.filter((b) => compact || b.lane === row.key) as band (band.uuid)}
        {const left = $derived(percent(band.from))}
        <a
          href={band.href}
          class="absolute top-1/2 flex h-5 min-w-1.5 -translate-y-1/2 items-center overflow-hidden rounded-full border border-series-3 bg-series-3/25 px-2 text-caption font-medium text-fg-1 hover:bg-series-3/40 focus-visible:z-10"
          style:left="{left}%"
          style:width="{Math.max(percent(band.to) - left, 0.4)}%"
          title="{band.label}, {house.clock.time(band.from)} to {band.to
            ? house.clock.time(band.to)
            : 'now'}"
        >
          <span class="truncate">{band.label}</span>
        </a>
      {/each}

      {#each grouped[li] as g, gi (g.marks[0].uuid)}
        {const tone = $derived(leadTone(g.marks))}
        <a
          href={g.marks[0].href}
          data-mark
          tabindex={gi === (cursor[li] ?? 0) ? 0 : -1}
          aria-label={describe(g)}
          class="absolute inset-y-0 z-[1] grid w-6 -translate-x-1/2 place-items-center rounded-control focus-visible:outline-offset-0 pointer-coarse:w-11"
          style:left="{g.x}px"
          onmouseenter={() => (tip = { lane: li, index: gi, pinned: false })}
          onmouseleave={() => !tip?.pinned && (tip = undefined)}
          onfocus={() => {
            cursor[li] = gi;
            tip = { lane: li, index: gi, pinned: false };
          }}
          onblur={() => !tip?.pinned && (tip = undefined)}
          onclick={(e) => onclick(e, li, gi)}
        >
          {#if g.marks.length > 1}
            <span
              class="grid h-4 min-w-4 place-items-center rounded-full px-1 text-caption leading-none font-semibold text-surface-0 tabular-nums ring-2 ring-surface-1 {TONE_BG[
                tone
              ]}"
            >
              {g.marks.length}
            </span>
          {:else if tone === 'muted'}
            <span class="h-3 w-0.5 rounded-full {TONE_BG[tone]}"></span>
          {:else}
            <span class="size-2.5 rounded-full ring-2 ring-surface-1 {TONE_BG[tone]}"></span>
          {/if}
        </a>
      {/each}

      {#if tip?.lane === li && grouped[li][tip.index]}
        {const g = $derived(grouped[li][tip.index])}
        {const first = $derived(g.marks[0])}
        <div
          class="pointer-events-none absolute z-20 w-60 overflow-hidden rounded-card border border-line-strong bg-surface-2 shadow-e3 {li <
            rows.length / 2 || rows.length === 1
            ? 'top-full mt-1'
            : 'bottom-full mb-1'}"
          style:left="{Math.min(Math.max(g.x - 120, 0), Math.max(width - 240, 0))}px"
          role="tooltip"
        >
          {#if first.poster}
            <img
              src={media.poster(first.uuid, 480)}
              alt=""
              class="aspect-video w-full bg-surface-3 object-cover"
            />
          {/if}
          <div class="p-2.5">
            <p class="text-meta text-fg-2 tabular-nums">
              {house.clock.time(first.at)}
              {#if g.marks.length > 1}
                to {house.clock.time(g.marks.at(-1)!.at)}
              {/if}
            </p>
            <p class="text-body font-medium">{first.headline}</p>
            {#if g.marks.length > 1}
              <p class="text-meta text-fg-2">{g.marks.length - 1} more clips close together</p>
            {/if}
            {#if tip.pinned}<p class="mt-1 text-meta text-accent-text">Tap again to open</p>{/if}
          </div>
        </div>
      {/if}
    </div>
  {/each}
</div>
