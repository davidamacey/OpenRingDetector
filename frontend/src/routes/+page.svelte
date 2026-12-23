<script lang="ts">
  import { api, media, unwrap, type Camera } from '#lib/api/client.js';
  import EventCard from '#lib/components/EventCard.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import VisitActions from '#lib/components/VisitActions.svelte';
  import { CATEGORY, headline } from '#lib/events.js';
  import { ago, money, span } from '#lib/format.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { system } from '#lib/stores/house.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';

  const overview = new Resource(() => unwrap(api.GET('/api/overview')));
  const view = $derived(overview.data);
  // A requested picture takes a few seconds, so look more often until it is there.
  const pending = $derived(view?.cameras.some((c) => c.snapshot_pending) ?? false);
  $effect(() => overview.poll(pending ? 3 : 20));

  const COUNTED = ['incident', 'wildlife', 'known', 'person', 'vehicle'] as const;
  const todo = $derived(system.data?.checks.filter((c) => c.state === 'todo') ?? []);

  async function look(camera: Camera) {
    try {
      const params = { path: { uuid: camera.uuid } };
      await unwrap(api.POST('/api/cameras/{uuid}/snapshot', { params }));
      await overview.load();
    } catch (err) {
      toast.error((err as Error).message);
    }
  }
</script>

<PageShell title="Overview" wide>
  <PageHeader
    title="Overview"
    description="The camera now, who you named is at the house, and the clips worth a look."
  />
  {#if overview.error}
    <div class="mb-4"><ErrorState message={overview.error} onretry={overview.load} /></div>
  {/if}
  {#if !view}
    {#if !overview.error}<Skeleton shape="split" />{/if}
  {:else}
    {#if todo.length}
      <a
        href="/system"
        class="mb-4 flex flex-wrap items-center gap-3 rounded-card border border-accent-line bg-accent-soft p-3 text-body"
      >
        <Icon name="info" class="text-accent-text" />
        <span class="flex-1">
          <span class="font-medium">Next step: {todo[0].title}.</span>
          {todo[0].detail}.
        </span>
        <span class="font-medium text-accent-text">Open setup</span>
      </a>
    {/if}

    <div class="split-grid">
      <section
        aria-label="Cameras"
        class="grid content-start gap-4 {view.cameras.length > 1 ? 'md:grid-cols-2' : ''}"
      >
        {#each view.cameras as camera (camera.uuid)}
          <article class="surface overflow-hidden">
            {#if camera.snapshot_at}
              <img
                src={media.snapshot(camera.uuid, camera.snapshot_at)}
                alt="Last picture from {camera.name}"
                fetchpriority="high"
                class="aspect-video w-full bg-surface-2 object-cover"
              />
            {:else}
              {const last = $derived(
                view.notable.find((e) => e.camera_uuid === camera.uuid && e.has_poster)
              )}
              {#if last}
                <a href="/events/{last.uuid}" class="block focus-visible:-outline-offset-2">
                  <img
                    src={media.poster(last.uuid, 1280)}
                    alt="{headline(last)}, the last notable event on {camera.name}"
                    fetchpriority="high"
                    class="aspect-video w-full bg-surface-2 object-cover"
                  />
                </a>
              {:else}
                <div class="grid aspect-video place-items-center bg-surface-2 text-fg-3">
                  <Icon name="camera" size={32} />
                </div>
              {/if}
            {/if}
            <div class="flex flex-wrap items-center gap-2 p-3">
              <div class="min-w-48 flex-1">
                <h2 class="text-title font-semibold">{camera.name}</h2>
                <p class="text-meta text-fg-2">
                  {#if camera.snapshot_pending}
                    Taking a picture
                  {:else if camera.snapshot_error}
                    <span class="text-warn-text">{camera.snapshot_error}</span>
                  {:else if camera.snapshot_at}
                    Picture from {ago(camera.snapshot_at)}
                  {:else}
                    No live picture yet. Look now takes one.
                  {/if}
                </p>
              </div>
              {#each view.scenes as scene (scene)}
                <span class="chip chip-accent"><Icon name="snowflake" size={12} /> {scene}</span>
              {/each}
              {#if camera.battery !== null}
                <span class="chip {camera.battery < 20 ? 'chip-warn' : ''}">
                  Battery {camera.battery}%
                </span>
              {/if}
              <button
                type="button"
                class="btn-sm"
                disabled={camera.snapshot_pending}
                onclick={() => look(camera)}
              >
                <Icon name="camera" size={14} /> Look now
              </button>
            </div>
          </article>
        {:else}
          <EmptyState
            icon="camera"
            title="No camera yet"
            description="Cameras appear here after you sign in to Ring."
          >
            {#snippet action()}<a class="btn btn-primary" href="/system">Open setup</a>{/snippet}
          </EmptyState>
        {/each}
      </section>

      <div class="grid content-start gap-4 sm:max-lg:grid-cols-2">
        <section
          class="surface p-4 {view.here_now.length ? 'border-success-line' : ''}"
          aria-labelledby="here"
        >
          <h2 id="here" class="mb-2 text-title font-semibold">At the house now</h2>
          {#each view.here_now as visit (visit.uuid)}
            <div
              class="flex flex-wrap items-center gap-2 border-t border-line py-2 first-of-type:border-0"
            >
              <span class="size-2 rounded-full bg-success"></span>
              <div class="min-w-36 flex-1">
                <p class="text-body font-medium">{visit.subject}</p>
                <p class="text-meta text-fg-2">
                  Since {house.clock.when(visit.arrived_at)}, {span(visit.minutes)}
                </p>
              </div>
              <div class="flex gap-2"><VisitActions {visit} onchange={overview.load} /></div>
            </div>
          {:else}
            <p class="text-body text-fg-2">
              Nobody you named is here. A visit starts when one of them arrives.
              <a href="/known" class="text-accent-text hover:underline">See who is known</a>
            </p>
          {/each}
        </section>

        {#if view.to_pay.length}
          <section class="surface border-warn-line p-4" aria-labelledby="pay">
            <h2 id="pay" class="mb-2 text-title font-semibold">To pay</h2>
            {#each view.to_pay as visit (visit.uuid)}
              <div
                class="flex flex-wrap items-center gap-2 border-t border-line py-2 first-of-type:border-0"
              >
                <div class="min-w-36 flex-1">
                  <p class="text-body font-medium">
                    {visit.subject}
                    {#if visit.amount}<span class="text-warn-text">{money(visit.amount)}</span>{/if}
                  </p>
                  <p class="text-meta text-fg-2">{house.clock.when(visit.arrived_at)}</p>
                </div>
                <div class="flex gap-2"><VisitActions {visit} onchange={overview.load} /></div>
              </div>
            {/each}
          </section>
        {/if}

        <section
          class="surface p-4 {view.to_pay.length ? 'sm:max-lg:col-span-2' : ''}"
          aria-labelledby="day"
        >
          <h2 id="day" class="mb-2 text-title font-semibold">Last 24 hours</h2>
          <ul class="grid grid-cols-2 gap-x-6">
            {#each COUNTED as key (key)}
              <li>
                <a
                  href="/timeline?category={key}"
                  class="flex items-center gap-2 rounded-control py-1 text-body hover:text-accent-text max-md:min-h-11 pointer-coarse:min-h-11"
                >
                  <Icon name={CATEGORY[key].icon} size={14} class="text-fg-3" />
                  <span class="flex-1 text-fg-2">{CATEGORY[key].label}</span>
                  <span class="font-medium tabular-nums">{view.last_24_hours[key] ?? 0}</span>
                </a>
              </li>
            {/each}
          </ul>
          {#if view.last_event_at}
            <p class="mt-2 text-meta text-fg-3">Last motion {ago(view.last_event_at)}</p>
          {/if}
        </section>
      </div>
    </div>

    <section class="mt-6" aria-labelledby="notable">
      <div class="mb-3 flex items-center justify-between">
        <h2 id="notable" class="text-title font-semibold">Worth a look</h2>
        <a
          href="/timeline"
          class="flex items-center text-body text-accent-text hover:underline max-md:min-h-11 pointer-coarse:min-h-11"
        >
          Whole timeline
        </a>
      </div>
      {#if view.notable.length}
        <div class="card-grid">
          {#each view.notable as event (event.uuid)}<EventCard {event} withDay />{/each}
        </div>
      {:else}
        <EmptyState
          icon="film"
          title="Nothing notable yet"
          description="Known visitors, wildlife, accidents and everything you set an alert for show up here."
        />
      {/if}
    </section>
  {/if}
</PageShell>
