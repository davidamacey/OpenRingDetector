<script lang="ts" module>
  /** The list as it was when the reader opened a clip. */
  let left: { href: string; items: CabinEvent[]; next: string | null; y: number } | undefined;
</script>

<script lang="ts">
  import { tick } from 'svelte';
  import { afterNavigate, beforeNavigate, goto } from '$app/navigation';
  import { page } from '$app/state';
  import { api, unwrap, type CabinEvent, type Category } from '#lib/api/client.js';
  import EventCard from '#lib/components/EventCard.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Segmented from '#lib/components/ui/Segmented.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { FILTERS } from '#lib/events.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';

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

  let typed = $state('');
  let items = $state.raw<CabinEvent[]>();
  let next = $state<string | null>(null);
  let error = $state('');
  let more = $state(false);
  let busy = $state(false);
  let turn = 0;

  function set(changes: Record<string, string>) {
    const url = new URL(page.url.href);
    for (const [key, value] of Object.entries(changes)) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    void goto(url, { reset: false });
  }

  function query(cursor?: string) {
    const until = day ? house.clock.endOfDay(day) : undefined;
    return {
      category: (category || undefined) as Category | undefined,
      q: words || undefined,
      to: until,
      starred: starred || undefined,
      subject: subject || undefined,
      cursor,
      limit: 36,
    };
  }

  async function load() {
    const mine = ++turn;
    busy = true;
    try {
      const result = await unwrap(api.GET('/api/events', { params: { query: query() } }));
      if (mine !== turn) return;
      ({ items, next } = result);
      error = '';
    } catch (err) {
      if (mine === turn) error = (err as Error).message;
    }
    if (mine === turn) busy = false;
  }

  async function loadMore() {
    if (!next || more) return;
    more = true;
    const mine = turn;
    try {
      const result = await unwrap(api.GET('/api/events', { params: { query: query(next) } }));
      if (mine === turn) {
        items = [...(items ?? []), ...result.items];
        next = result.next;
      }
    } catch (err) {
      error = (err as Error).message;
    }
    more = false;
  }

  $effect(() => {
    typed = words;
    void load();
  });

  // Coming back from a clip puts the reader where they were, older clips included.
  beforeNavigate(() => {
    if (items) left = { href: page.url.href, items, next, y: scrollY };
  });
  afterNavigate(async ({ type }) => {
    if (type !== 'popstate' || left?.href !== page.url.href) return;
    turn++;
    busy = false;
    ({ items, next } = left);
    await tick();
    scrollTo(0, left.y);
  });

  function whenVisible(node: HTMLElement) {
    const watcher = new IntersectionObserver((e) => e[0].isIntersecting && void loadMore(), {
      rootMargin: '600px',
    });
    watcher.observe(node);
    return () => watcher.disconnect();
  }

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
</script>

{#snippet clear()}<a class="btn" href="/timeline">Show all clips</a>{/snippet}

<PageShell title="Timeline" wide>
  <PageHeader title="Timeline" description="Every clip, newest first." />

  <div class="mb-5 flex flex-wrap items-center gap-2 md:gap-3">
    <form
      class="relative w-full md:max-lg:flex-1 lg:w-80"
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
      Up to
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

  {#if error}<div class="mb-4"><ErrorState message={error} onretry={load} /></div>{/if}
  {#if !items}
    {#if !error}<Skeleton shape="cards" count={12} />{/if}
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
    <div class="card-grid {busy ? 'opacity-60' : ''}" aria-busy={busy}>
      {#each items as event (event.uuid)}<EventCard {event} withDay />{/each}
    </div>
  {:else}
    {#each days as group (group.key)}
      <section class="mb-6 {busy ? 'opacity-60' : ''}" aria-labelledby="day-{group.key}">
        <h2
          id="day-{group.key}"
          class="sticky top-0 z-10 -mx-1 mb-2 bg-surface-0/95 px-1 py-2 text-title font-semibold"
        >
          {group.title}
        </h2>
        <div class="card-grid">
          {#each group.items as event (event.uuid)}<EventCard {event} />{/each}
        </div>
      </section>
    {/each}
    {#if next}
      <div class="py-4 text-center" {@attach whenVisible}>
        <button type="button" class="btn" disabled={more} onclick={loadMore}>Older clips</button>
      </div>
    {/if}
  {/if}
</PageShell>
