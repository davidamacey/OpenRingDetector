<script lang="ts">
  import { goto } from '$app/navigation';
  import { page } from '$app/state';
  import { LANES, shiftDay } from '#lib/activity.js';
  import {
    loadDay,
    loadDays,
    loadWeek,
    stripBand,
    stripMark,
    type DayActivity,
  } from '#lib/activityData.js';
  import ClipRows from '#lib/components/activity/ClipRows.svelte';
  import DayBars from '#lib/components/activity/DayBars.svelte';
  import DayStrip from '#lib/components/activity/DayStrip.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Segmented from '#lib/components/ui/Segmented.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { dayHref } from '#lib/events.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';

  // The address holds the day and the range, so a day can be bookmarked and gone back to.
  const today = $derived(house.clock.dayKey(new Date()));
  const asked = $derived(page.url.searchParams.get('day') ?? '');
  const day = $derived(/^\d{4}-\d{2}-\d{2}$/.test(asked) ? asked : today);
  const week = $derived(page.url.searchParams.get('range') === 'week');

  const one = new Resource(() => loadDay(day, house.clock));
  const seven = new Resource(() => loadWeek(day, house.clock));
  $effect(() => {
    void [day, house.clock];
    void (week ? seven.load() : one.load());
  });

  let innerWidth = $state(1440);
  const chartDays = $derived(innerWidth < 768 ? 14 : 30);
  const chart = new Resource(() => loadDays(shiftDay(today, 1 - chartDays), today, house.clock));
  $effect(() => {
    void [chartDays, today];
    void chart.load();
  });

  function go(changes: { day?: string; range?: string }) {
    const url = new URL(page.url.href);
    for (const [key, value] of Object.entries(changes)) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    void goto(url, { reset: false });
  }

  const fmt = (key: string, options: Intl.DateTimeFormatOptions) =>
    new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', ...options }).format(
      new Date(`${key}T12:00:00Z`)
    );
  const title = $derived(
    week
      ? `${fmt(shiftDay(day, -6), { month: 'short', day: 'numeric' })} to ${fmt(day, { month: 'short', day: 'numeric' })}`
      : fmt(day, { weekday: 'long', month: 'long', day: 'numeric' })
  );

  const KINDS = [
    ['known', 'with someone known', 'with someone known'],
    ['person', 'with people', 'with people'],
    ['vehicle', 'with a vehicle', 'with vehicles'],
    ['wildlife', 'wildlife', 'wildlife'],
    ['incident', 'to check', 'to check'],
  ] as const;

  /** "14 clips · 1 visit · 2 wildlife": what the day held, worth-a-look kinds only. */
  function facts(days: DayActivity[]): string[] {
    const clips = days.reduce((n, d) => n + d.marks.length, 0);
    const visits = new Set(days.flatMap((d) => d.visits.map((v) => v.uuid))).size;
    const out = [`${clips} ${clips === 1 ? 'clip' : 'clips'}`];
    if (visits) out.push(`${visits} ${visits === 1 ? 'visit' : 'visits'}`);
    for (const [kind, one, many] of KINDS) {
      const n = days.reduce((s, d) => s + (d.counts[kind] ?? 0), 0);
      if (n) out.push(`${n} ${n === 1 ? one : many}`);
    }
    return out;
  }

  const view = $derived(week ? seven.data : one.data ? [one.data] : undefined);
  const error = $derived(week ? seven.error : one.error);
  const stale = $derived(
    view !== undefined && (week ? view.at(-1)?.day !== day : view[0]?.day !== day)
  );
  const empty = $derived(view?.every((d) => !d.marks.length && !d.visits.length) ?? false);
</script>

<svelte:window bind:innerWidth />

<PageShell title="Activity" wide>
  <header class="mb-5 flex flex-wrap items-center justify-between gap-x-4 gap-y-3">
    <div class="min-w-0">
      <h1 class="text-h1 font-semibold">Activity</h1>
      <p class="text-body text-fg-2 tabular-nums" aria-live="polite">{title}</p>
    </div>
    <div class="flex flex-wrap items-center gap-2">
      <div class="flex items-center gap-1">
        <button
          type="button"
          class="btn btn-icon"
          aria-label={week ? 'The week before' : 'Previous day with clips'}
          disabled={!week && one.data?.day === day && !one.data.previous_day}
          onclick={() =>
            go({
              day: week ? shiftDay(day, -7) : (one.data?.previous_day ?? shiftDay(day, -1)),
            })}
        >
          <Icon name="chevron-left" size={16} />
        </button>
        <button
          type="button"
          class="btn btn-icon"
          aria-label={week ? 'The week after' : 'Next day'}
          disabled={day >= today}
          onclick={() => {
            const next = week ? shiftDay(day, 7) : (one.data?.next_day ?? shiftDay(day, 1));
            go({ day: next >= today ? '' : next });
          }}
        >
          <Icon name="chevron-right" size={16} />
        </button>
      </div>
      <button type="button" class="btn" disabled={day === today} onclick={() => go({ day: '' })}>
        Today
      </button>
      <a class="btn" href="/activity/wildlife">
        <Icon name="paw-print" size={14} /> Wildlife and snow
      </a>
      <Segmented
        label="Range"
        options={[
          { value: '', label: 'Day' },
          { value: 'week', label: 'Week' },
        ]}
        value={week ? 'week' : ''}
        onchange={(range) => go({ range })}
      />
    </div>
  </header>

  {#if error}
    <div class="mb-4">
      <ErrorState message={error} onretry={week ? seven.load : one.load} />
    </div>
  {/if}

  {#if !view}
    {#if !error}
      <div class="surface p-4"><Skeleton shape="strip" count={week ? 7 : 6} /></div>
    {/if}
  {:else}
    <div class="grid gap-6 transition-opacity {stale ? 'opacity-60' : ''}" aria-busy={stale}>
      <section class="surface p-4 md:p-5" aria-labelledby="day-bar">
        <h2 id="day-bar" class="sr-only">{title}</h2>
        <p class="mb-4 flex flex-wrap gap-x-2 text-body text-fg-2 tabular-nums">
          {#each facts(view) as fact, i (fact)}
            {#if i}<span aria-hidden="true" class="text-fg-3">·</span>{/if}
            <span class={i === 0 ? 'font-medium text-fg-1' : ''}>{fact}</span>
          {/each}
        </p>
        {#if empty}
          <EmptyState
            icon="film"
            title={week ? 'Nothing this week' : `Nothing on ${title}`}
            description="The camera saw no motion."
          >
            {#snippet action()}
              {#if !week && one.data?.previous_day}
                <a class="btn" href={dayHref(one.data.previous_day)}>
                  <Icon name="chevron-left" size={14} /> Previous day with clips
                </a>
              {/if}
            {/snippet}
          </EmptyState>
        {:else if week}
          <div class="grid gap-1">
            {#each view as d, i (d.day)}
              <div class="grid grid-cols-[4.5rem_minmax(0,1fr)] items-end gap-x-3">
                <a
                  href={dayHref(d.day)}
                  class="flex items-center rounded-control text-meta text-fg-2 hover:text-accent-text max-md:min-h-11 md:h-9 pointer-coarse:min-h-11"
                >
                  {fmt(d.day, { weekday: 'short', day: 'numeric' })}
                </a>
                <DayStrip
                  start={d.starts_at}
                  end={d.ends_at}
                  lanes={LANES}
                  marks={d.marks.map(stripMark)}
                  bands={d.visits.map(stripBand)}
                  compact
                  axis={i === 0}
                  label="{fmt(d.day, { weekday: 'long', month: 'long', day: 'numeric' })}, {d.marks
                    .length} clips"
                />
              </div>
            {/each}
          </div>
        {:else}
          <DayStrip
            start={view[0].starts_at}
            end={view[0].ends_at}
            lanes={LANES}
            marks={view[0].marks.map(stripMark)}
            bands={view[0].visits.map(stripBand)}
            label="{title}, clips by kind"
          />
        {/if}
      </section>

      {#if !week && view[0].marks.length}
        <section aria-labelledby="clips">
          <div class="mb-3 flex items-baseline justify-between gap-3">
            <h2 id="clips" class="text-title font-semibold">Clips of the day</h2>
            {#if view[0].marks_more}
              <p class="text-meta text-fg-3">The first {view[0].marks.length} clips</p>
            {/if}
          </div>
          <ClipRows marks={view[0].marks} />
        </section>
      {/if}
    </div>
  {/if}

  <section class="surface mt-6 p-4 md:p-5" aria-labelledby="per-day">
    <h2 id="per-day" class="mb-3 text-title font-semibold">Last {chartDays} days</h2>
    {#if chart.error}
      <ErrorState message={chart.error} onretry={chart.load} />
    {:else if !chart.data}
      <div
        class="shimmer h-48 rounded-control bg-surface-2"
        role="status"
        aria-label="Loading"
      ></div>
    {:else if chart.data.every((d) => !Object.keys(d.counts).length)}
      <p class="text-body text-fg-2">No clips in these {chartDays} days.</p>
    {:else}
      <DayBars days={chart.data} label="Clips per day for the last {chartDays} days, by kind" />
    {/if}
  </section>
</PageShell>
