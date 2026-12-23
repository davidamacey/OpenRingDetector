<!-- Each stay of one subject, newest first, with paying. -->
<script lang="ts">
  import { api, media, unwrap, type Visit } from '#lib/api/client.js';
  import { money, span } from '#lib/format.js';
  import { stay } from '#lib/known.js';
  import { Pager } from '#lib/pager.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import Thumb from '../Thumb.svelte';
  import EmptyState from '../ui/EmptyState.svelte';
  import ErrorState from '../ui/ErrorState.svelte';
  import Icon from '../ui/Icon.svelte';
  import Skeleton from '../ui/Skeleton.svelte';
  import VisitActions from '../VisitActions.svelte';

  let { subject, onchange }: { subject: string; onchange: () => void } = $props();

  const list = new Pager<Visit>(
    (cursor, limit) =>
      unwrap(api.GET('/api/visits', { params: { query: { subject, cursor, limit } } })),
    20
  );
  $effect(() => {
    void subject;
    void list.load();
  });
</script>

<section aria-labelledby="visits">
  <h2 id="visits" class="mb-2 text-title font-semibold">Visits</h2>
  {#if list.error}
    <div class="mb-3"><ErrorState message={list.error} onretry={list.retry} /></div>
  {/if}
  {#if !list.items}
    {#if !list.error}<Skeleton shape="rows" />{/if}
  {:else if !list.items.length}
    <EmptyState
      icon="wallet"
      title="No visits yet"
      description="A visit starts the next time it arrives on a new clip."
    />
  {:else}
    <ul class="surface divide-y divide-line">
      {#each list.items as visit (visit.uuid)}
        <li
          id="visit-{visit.uuid}"
          class="grid scroll-mt-20 grid-cols-[5rem_minmax(0,1fr)] items-center gap-3 p-3 target:bg-accent-soft sm:grid-cols-[6rem_minmax(0,1fr)_auto]"
        >
          {#if visit.arrival_event}
            <a href="/events/{visit.arrival_event}" aria-label="The arrival clip">
              <Thumb
                src={media.poster(visit.arrival_event, 240)}
                icon="film"
                class="aspect-video rounded-control"
              />
            </a>
          {:else}
            <Thumb icon="film" class="aspect-video rounded-control" />
          {/if}
          <div class="min-w-0">
            <p class="flex flex-wrap items-center gap-x-2 gap-y-1 text-body font-medium">
              {stay(visit, house.clock)}
              {#if !visit.departed_at}
                <span class="chip chip-success">There now</span>
              {:else if visit.paid_at}
                <span class="chip chip-success">
                  <Icon name="check" size={12} /> Paid {money(visit.amount)}
                </span>
              {:else if visit.payment_due}
                <span class="chip chip-warn">To pay {money(visit.amount)}</span>
              {/if}
            </p>
            {#if visit.minutes}
              <p class="text-meta text-fg-2 tabular-nums">Stayed {span(visit.minutes)}</p>
            {/if}
          </div>
          <div class="flex flex-wrap items-center gap-2 max-sm:col-span-full">
            {#if visit.departure_event}
              <a class="btn-sm" href="/events/{visit.departure_event}">Departure clip</a>
            {/if}
            <VisitActions
              {visit}
              onchange={(v) => {
                list.replace(v);
                onchange();
              }}
            />
          </div>
        </li>
      {/each}
    </ul>
    {#if list.next}
      <div class="py-3 text-center">
        <button type="button" class="btn" disabled={list.more} onclick={list.loadMore}>
          Older visits
        </button>
      </div>
    {/if}
  {/if}
</section>
