<script lang="ts">
  import { api, unwrap } from '#lib/api/client.js';
  import DaySummary from '#lib/components/DaySummary.svelte';
  import EventCard from '#lib/components/EventCard.svelte';
  import CameraTile from '#lib/components/overview/CameraTile.svelte';
  import HouseState from '#lib/components/overview/HouseState.svelte';
  import LastStay from '#lib/components/overview/LastStay.svelte';
  import TodayCard from '#lib/components/overview/TodayCard.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import VisitActions from '#lib/components/VisitActions.svelte';
  import { dayHref } from '#lib/events.js';
  import { money, span } from '#lib/format.js';
  import { loadKnownLately, loadToday } from '#lib/overviewData.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { system } from '#lib/stores/house.svelte.js';

  const overview = new Resource(() => unwrap(api.GET('/api/overview')));
  const view = $derived(overview.data);
  // A requested picture takes a few seconds, so look more often until it is there.
  const pending = $derived(view?.cameras.some((c) => c.snapshot_pending) ?? false);
  $effect(() => overview.poll(pending ? 3 : 20));

  // Read again with each overview, from it when the server sends them.
  const today = new Resource(() => loadToday(overview.data!, house.clock));
  const lately = new Resource(() => loadKnownLately(overview.data!, house.clock));
  $effect(() => {
    if (!view) return;
    void today.load();
    void lately.load();
  });

  const todo = $derived(system.data?.checks.filter((c) => c.state === 'todo') ?? []);
  const WEEK = 7 * 86_400_000;
  const notable = $derived(
    view?.notable.filter((e) => Date.now() - Date.parse(e.occurred_at) < WEEK).slice(0, 4) ?? []
  );

  async function look(camera: string) {
    await unwrap(api.POST('/api/cameras/{uuid}/snapshot', { params: { path: { uuid: camera } } }));
    await overview.load();
  }
</script>

<PageShell title="Overview" wide>
  <h1 class="mb-5 text-h1 font-semibold">Overview</h1>
  {#if overview.error}
    <div class="mb-4"><ErrorState message={overview.error} onretry={overview.load} /></div>
  {/if}
  {#if !view}
    {#if !overview.error}<Skeleton shape="tile" />{/if}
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

    <div class="grid items-start gap-4 md:grid-cols-2 lg:grid-cols-12">
      <section
        aria-label="Cameras"
        class="order-3 grid content-start gap-4 md:order-none lg:col-span-5 {view.to_pay.length
          ? 'md:row-span-2'
          : ''}"
      >
        {#each view.cameras as camera (camera.uuid)}
          <CameraTile {camera} {view} onlook={() => look(camera.uuid)} />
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

      <!-- One column beside the camera on a wide screen; its cards join the grid below that. -->
      <div class="contents lg:col-span-7 lg:flex lg:flex-col lg:gap-4">
        {#if view.summary}
          <!-- First on a phone, where the morning alert opens this page. -->
          <section
            class="surface order-1 grid gap-2 p-4 md:order-first md:col-span-2 lg:order-none"
            aria-labelledby="told"
          >
            <h2 id="told" class="text-title font-semibold">
              {house.clock.day(view.summary.starts_at)}
            </h2>
            <DaySummary summary={view.summary} />
            <a
              href={dayHref(view.summary.day)}
              class="flex w-fit items-center gap-0.5 text-body text-accent-text hover:underline max-md:min-h-11 pointer-coarse:min-h-11"
            >
              See the clips <Icon name="chevron-right" size={14} />
            </a>
          </section>
        {/if}

        <section
          class="surface order-1 p-4 md:order-none {view.here_now.length
            ? 'border-success-line'
            : ''}"
          aria-labelledby="here"
        >
          <h2 id="here" class="mb-2 text-title font-semibold">At the house now</h2>
          <HouseState house={view.house} onchange={overview.load} />
          {#each view.here_now as visit (visit.uuid)}
            <div class="flex flex-wrap items-center gap-2 border-b border-line py-2">
              <span class="size-2 rounded-full bg-success" aria-hidden="true"></span>
              <a
                href="/visits/{visit.uuid}"
                class="min-w-36 flex-1 rounded-control hover:text-accent-text"
              >
                <span class="block text-body font-medium">{visit.subject}</span>
                <span class="block text-meta text-fg-2">
                  Since {house.clock.when(visit.arrived_at)}, {span(visit.minutes)}
                </span>
              </a>
              <div class="flex gap-2"><VisitActions {visit} onchange={overview.load} /></div>
            </div>
          {:else}
            <p class="border-b border-line pb-3 text-body text-fg-2">
              Nobody you named is here. A visit starts when one of them arrives.
            </p>
          {/each}

          <LastStay />

          <h3 class="mt-3 mb-1 text-meta font-medium text-fg-2">Known lately</h3>
          {#if lately.data?.length}
            <ul class="grid gap-1">
              {#each lately.data.slice(0, 4) as k (k.subject_uuid)}
                <li>
                  <a
                    href="/known/{k.subject_uuid}"
                    class="flex items-center gap-2 rounded-control py-1 text-body hover:text-accent-text max-md:min-h-11 pointer-coarse:min-h-11"
                  >
                    <span class="flex-1">
                      <span class="font-medium">{k.subject}</span>
                      <span class="text-fg-2">
                        {#if k.visits_this_week}
                          {k.visits_this_week}
                          {k.visits_this_week === 1 ? 'visit' : 'visits'} this week,
                        {/if}
                        {#if k.last_visit}last {house.clock.when(k.last_visit.arrived_at)}{/if}
                      </span>
                    </span>
                    <Icon name="chevron-right" size={14} class="shrink-0 text-fg-3" />
                  </a>
                </li>
              {/each}
            </ul>
          {:else if lately.data}
            <p class="text-body text-fg-2">
              Nobody you named has come yet.
              <a href="/known" class="text-accent-text hover:underline">Name a car</a>
            </p>
          {:else if !lately.error}
            <div
              class="shimmer h-5 w-2/3 rounded-chip bg-surface-2"
              role="status"
              aria-label="Loading"
            ></div>
          {/if}
        </section>

        {#if view.to_pay.length}
          <section class="surface order-2 border-warn-line p-4 md:order-none" aria-labelledby="pay">
            <h2 id="pay" class="mb-2 text-title font-semibold">To pay</h2>
            {#each view.to_pay as visit (visit.uuid)}
              <div
                class="flex flex-wrap items-center gap-2 border-t border-line py-2 first-of-type:border-0"
              >
                <a
                  href="/visits/{visit.uuid}"
                  class="min-w-36 flex-1 rounded-control hover:text-accent-text"
                >
                  <span class="block text-body font-medium">
                    {visit.subject}
                    {#if visit.amount}<span class="text-warn-text">{money(visit.amount)}</span>{/if}
                  </span>
                  <span class="block text-meta text-fg-2">
                    {house.clock.when(visit.arrived_at)}
                  </span>
                </a>
                <div class="flex gap-2"><VisitActions {visit} onchange={overview.load} /></div>
              </div>
            {/each}
          </section>
        {/if}

        <div class="order-4 md:order-none md:col-span-2">
          <TodayCard
            today={today.data}
            error={today.error}
            lastMotion={view.last_event_at}
            onretry={today.load}
          />
        </div>
      </div>
    </div>

    <section class="mt-6" aria-labelledby="notable">
      <div class="mb-3 flex items-center justify-between">
        <h2 id="notable" class="text-title font-semibold">Worth a look</h2>
        <a
          href="/timeline"
          class="flex items-center gap-0.5 text-body text-accent-text hover:underline max-md:min-h-11 pointer-coarse:min-h-11"
        >
          Open the timeline <Icon name="chevron-right" size={14} />
        </a>
      </div>
      {#if notable.length}
        <div
          class="grid gap-3 max-md:-mx-4 max-md:auto-cols-[75%] max-md:grid-flow-col max-md:snap-x max-md:snap-mandatory max-md:overflow-x-auto max-md:px-4 max-md:[scrollbar-width:none] md:grid-cols-3 lg:grid-cols-4 [&>*]:snap-start md:max-lg:[&>*:nth-child(4)]:hidden"
        >
          {#each notable as event (event.uuid)}<EventCard {event} withDay />{/each}
        </div>
      {:else}
        <p
          class="rounded-card border border-dashed border-line-strong px-4 py-6 text-center text-body text-fg-2"
        >
          Nothing worth a look this week.
        </p>
      {/if}
    </section>
  {/if}
</PageShell>
