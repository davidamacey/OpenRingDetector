<script lang="ts" module>
  /** The list as it was when the reader opened a clip. */
  let left: { href: string; items: CabinEvent[]; next: string | null; y: number } | undefined;
</script>

<script lang="ts">
  import { tick } from 'svelte';
  import { afterNavigate, beforeNavigate, goto } from '$app/navigation';
  import { page } from '$app/state';
  import { api, unwrap, type CabinEvent, type Category } from '#lib/api/client.js';
  import DaySummary from '#lib/components/DaySummary.svelte';
  import EventCard from '#lib/components/EventCard.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Segmented from '#lib/components/ui/Segmented.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { dayHref, FILTERS, foldQuiet, isQuiet, quietRun } from '#lib/events.js';
  import { Pager } from '#lib/pager.svelte.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { loadSummaries } from '#lib/summaries.js';

  // The address holds the filters, so a view can be bookmarked, shared and gone back to.
  const params = $derived(page.url.searchParams);
  const category = $derived(params.get('category') ?? '');
  const words = $derived(params.get('q') ?? '');
  const day = $derived(params.get('day') ?? '');
  const starred = $derived(params.has('starred'));
  const subject = $derived(params.get('subject') ?? '');
  const filtered = $derived(Boolean(words || category || starred || day || subject));

  const subjects = new Resource(() => unwrap(api.GET('/api/subjects')));
  $effect(() => {
    if (subject) void subjects.load();
  });
  const who = $derived(subjects.data?.find((s) => s.uuid === subject)?.name ?? 'one of the known');

  // What is typed follows the address, and can be changed before it is searched for.
  let typed = $derived(words);

  function set(changes: Record<string, string>) {
    const url = new URL(page.url.href);
    for (const [key, value] of Object.entries(changes)) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    void goto(url, { reset: false });
  }

  const list = new Pager<CabinEvent>(
    (cursor, limit) =>
      unwrap(
        api.GET('/api/events', {
          params: {
            query: {
              category: (category || undefined) as Category | undefined,
              q: words || undefined,
              to: day ? house.clock.endOfDay(day) : undefined,
              starred: starred || undefined,
              subject: subject || undefined,
              cursor,
              limit,
            },
          },
        })
      ),
    36
  );
  const items = $derived(list.items);

  // Runs again only when a filter in the address changes.
  $effect(() => {
    void [category, words, day, starred, subject, house.clock];
    void list.load();
  });

  // Coming back from a clip puts the reader where they were, older clips included, then reads
  // the list again so a clip starred or named meanwhile shows it.
  beforeNavigate(() => {
    if (list.items) left = { href: page.url.href, items: list.items, next: list.next, y: scrollY };
  });
  afterNavigate(async ({ type }) => {
    if (type !== 'popstate' || left?.href !== page.url.href) return;
    list.restore(left);
    await tick();
    scrollTo(0, left.y);
    void list.refresh();
  });

  function whenVisible(node: HTMLElement) {
    const watcher = new IntersectionObserver((e) => e[0].isIntersecting && void list.loadMore(), {
      rootMargin: '600px',
    });
    watcher.observe(node);
    return () => watcher.disconnect();
  }

  // Runs of quiet clips opened by the reader, by their first clip.
  let unfolded = $state<string[]>([]);

  const days = $derived.by(() => {
    const groups: { key: string; title: string; items: CabinEvent[] }[] = [];
    for (const e of items ?? []) {
      const key = house.clock.dayKey(e.occurred_at);
      if (groups.at(-1)?.key !== key)
        groups.push({ key, title: house.clock.day(e.occurred_at), items: [] });
      groups.at(-1)!.items.push(e);
    }
    return groups;
  });

  // Each day's summary, unless a filter shows only some of its clips. A string, so the server is
  // asked again only when the loaded days change.
  const toldDays = $derived(
    words || category || starred || subject ? '' : days.map((d) => d.key).join()
  );
  const told = new Resource(() => loadSummaries(toldDays ? toldDays.split(',') : []));
  $effect(() => {
    if (toldDays) void told.load();
  });
</script>

{#snippet clear()}<a class="btn" href="/timeline">Show all clips</a>{/snippet}

<PageShell title="Timeline" wide>
  <PageHeader
    title="Timeline"
    description="Every clip from the camera, newest first. Search by what is in it, or open one to see what was found and to name a car or person."
  />

  <div class="mb-5 flex flex-wrap items-center gap-2 md:gap-3">
    <form
      class="relative w-full lg:w-80"
      role="search"
      onsubmit={(e) => {
        e.preventDefault();
        set({ q: typed.trim() });
      }}
    >
      <Icon name="search" class="absolute top-1/2 left-2.5 -translate-y-1/2 text-fg-3" />
      <input
        class="input pl-8"
        type="search"
        enterkeyhint="search"
        maxlength="200"
        aria-label="Search the clips"
        placeholder="Search: ladder, delivery van, snow"
        bind:value={typed}
        oninput={() => typed === '' && words && set({ q: '' })}
      />
    </form>
    <Segmented
      label="Kind"
      options={FILTERS}
      value={category}
      onchange={(value) => set({ category: value })}
    />
    <button
      type="button"
      class="btn"
      aria-pressed={starred}
      title="Clips you keep for good"
      onclick={() => set({ starred: starred ? '' : '1' })}
    >
      <Icon name="star" size={14} /> Kept
    </button>
    <label class="flex items-center gap-2 text-meta text-fg-2">
      Go to day
      <input
        class="input w-auto"
        type="date"
        value={day}
        onchange={(e) => set({ day: e.currentTarget.value })}
      />
    </label>
    {#if subject}
      <button
        type="button"
        class="btn"
        aria-pressed="true"
        aria-label="Stop showing only {who}"
        onclick={() => set({ subject: '' })}
      >
        Only {who}
        <Icon name="x" size={14} />
      </button>
    {/if}
  </div>

  {#if list.error}<div class="mb-4">
      <ErrorState message={list.error} onretry={list.retry} />
    </div>{/if}
  {#if !items}
    {#if !list.error}<Skeleton shape="cards" count={12} />{/if}
  {:else if !items.length}
    <EmptyState
      icon="film"
      title={filtered ? 'No clip matches' : 'No clips yet'}
      description={words
        ? 'The search looks at the pictures and the summaries. Try the thing itself: red car, ladder, dog.'
        : filtered
          ? 'Nothing was recorded that fits all of the filters.'
          : 'Clips appear here a minute or two after the camera sees motion.'}
      action={filtered ? clear : undefined}
    />
  {:else if words}
    <p class="mb-3 text-meta text-fg-2">Best match first</p>
    <div class="card-grid {list.busy ? 'opacity-60' : ''}" aria-busy={list.busy}>
      {#each items as event (event.uuid)}<EventCard {event} withDay />{/each}
    </div>
  {:else}
    {#each days as group (group.key)}
      {const summary = $derived(toldDays ? told.data?.get(group.key) : undefined)}
      <section class="mb-6 {list.busy ? 'opacity-60' : ''}" aria-labelledby="day-{group.key}">
        <div
          class="sticky top-0 z-10 -mx-1 mb-2 flex items-center justify-between gap-3 bg-surface-0/95 px-1 py-2"
        >
          <h2 id="day-{group.key}" class="text-title font-semibold">{group.title}</h2>
          <a
            href={dayHref(group.key)}
            class="flex items-center gap-0.5 text-body text-accent-text hover:underline max-md:min-h-11 pointer-coarse:min-h-11"
          >
            Open the day <Icon name="chevron-right" size={14} />
          </a>
        </div>
        {#if summary}
          <div class="mb-3 grid max-w-3xl gap-1"><DaySummary {summary} /></div>
        {/if}
        <div class="card-grid">
          {#each foldQuiet(group.items, isQuiet) as row (row.kind === 'clip' ? row.event.uuid : `q-${row.events[0].uuid}`)}
            {#if row.kind === 'clip'}
              <EventCard event={row.event} />
            {:else if unfolded.includes(row.events[0].uuid)}
              {#each row.events as event (event.uuid)}<EventCard {event} />{/each}
            {:else}
              <button
                type="button"
                class="col-span-full flex items-center gap-3 rounded-card border border-dashed border-line-strong px-3 py-2.5 text-left text-body text-fg-2 hover:bg-surface-1 max-md:min-h-11"
                aria-expanded="false"
                onclick={() => (unfolded = [...unfolded, row.events[0].uuid])}
              >
                <Icon name="minus" size={16} class="text-fg-3" />
                <span class="flex-1">
                  {quietRun(
                    row.events.length,
                    house.clock.time(row.events.at(-1)!.occurred_at),
                    house.clock.time(row.events[0].occurred_at)
                  )}
                </span>
                <span class="text-meta text-accent-text">Show</span>
              </button>
            {/if}
          {/each}
        </div>
      </section>
    {/each}
    {#if list.next}
      <div class="py-4 text-center" {@attach whenVisible}>
        <button type="button" class="btn" disabled={list.more} onclick={list.loadMore}>
          Older clips
        </button>
      </div>
    {/if}
  {/if}
</PageShell>
