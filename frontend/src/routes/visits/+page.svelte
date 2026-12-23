<script lang="ts">
  import { api, media, unwrap, type Visit } from '#lib/api/client.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import Thumb from '#lib/components/Thumb.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Segmented from '#lib/components/ui/Segmented.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import VisitActions from '#lib/components/VisitActions.svelte';
  import { money, span } from '#lib/format.js';
  import { Pager } from '#lib/pager.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';

  let filter = $state('');
  let removing = $state<Visit>();

  const list = new Pager<Visit>(
    (cursor, limit) =>
      unwrap(
        api.GET('/api/visits', {
          params: { query: { unpaid: filter === 'unpaid', cursor, limit } },
        })
      ),
    40
  );
  const items = $derived(list.items);
  $effect(() => {
    void filter;
    void list.load();
  });

  async function remove(visit: Visit) {
    removing = undefined;
    try {
      const params = { path: { uuid: visit.uuid } };
      await unwrap(api.DELETE('/api/visits/{uuid}', { params }));
      toast.success('Visit deleted');
      list.remove(visit);
    } catch (err) {
      toast.error((err as Error).message);
    }
  }

  const ENDED = {
    seen_leaving: 'Seen leaving',
    gone: 'No longer there',
    timeout: 'Not seen again',
    manual: 'Ended by you',
  };

  function when(visit: Visit): string {
    const from = house.clock.when(visit.arrived_at);
    if (!visit.departed_at) return `Since ${from}`;
    if (visit.from_history && visit.departed_at === visit.arrived_at) return `Seen ${from}`;
    const unseen =
      visit.from_history ||
      visit.departure_reason === 'gone' ||
      visit.departure_reason === 'timeout';
    return `${from}${unseen ? ', last seen' : ' to'} ${house.clock.until(visit.arrived_at, visit.departed_at)}`;
  }
</script>

{#snippet nameOne()}<a class="btn" href="/known">See who is known</a>{/snippet}

<PageShell title="Visits">
  <PageHeader
    title="Visits"
    description="Each stay of a vehicle or person you named under Known: when it arrived, when it left, and whether you paid. Stays found in older clips say From history and are owed only once you mark them paid."
  >
    {#snippet actions()}
      <Segmented
        label="Show"
        options={[
          { value: '', label: 'All' },
          { value: 'unpaid', label: 'To pay' },
        ]}
        value={filter}
        onchange={(value) => (filter = value)}
      />
    {/snippet}
  </PageHeader>

  {#if list.error}<div class="mb-4">
      <ErrorState message={list.error} onretry={list.retry} />
    </div>{/if}
  {#if !items}
    {#if !list.error}<Skeleton shape="rows" />{/if}
  {:else if !items.length}
    <EmptyState
      icon="wallet"
      title={filter ? 'Everything is paid' : 'No visits yet'}
      description={filter
        ? 'A visit to pay for shows here after the vehicle or person leaves.'
        : 'A visit shows here once a vehicle or person you named under Known is seen, on a new clip or an old one.'}
      action={filter ? undefined : nameOne}
    />
  {:else}
    <ul class="surface divide-y divide-line">
      {#each items as visit (visit.uuid)}
        <li
          class="grid grid-cols-[6rem_minmax(0,1fr)_auto] items-center gap-3 p-3 lg:grid-cols-[6rem_minmax(0,1fr)_auto_auto]"
        >
          <Thumb
            src={visit.arrival_event ? media.poster(visit.arrival_event, 240) : undefined}
            icon="film"
            class="aspect-video rounded-control"
          />
          <div class="min-w-0">
            <p class="flex flex-wrap items-center gap-x-2 gap-y-1 text-body font-medium">
              {visit.subject}
              {#if visit.from_history}
                <span class="chip" title="Found afterwards in an old clip; no alert was sent">
                  <Icon name="film" size={12} /> From history
                </span>
              {/if}
              {#if !visit.departed_at}
                <span class="chip chip-success">There now</span>
              {:else if visit.paid_at}
                <span class="chip chip-success">
                  <Icon name="check" size={12} /> Paid {money(visit.amount)}
                </span>
              {:else if visit.payment_due}
                <span class="chip chip-warn">To pay {money(visit.amount)}</span>
              {:else if visit.departure_reason && !visit.from_history}
                <span class="chip">{ENDED[visit.departure_reason]}</span>
              {/if}
            </p>
            <p class="mt-0.5 text-meta text-fg-2 tabular-nums">{when(visit)}</p>
            {#if visit.minutes}
              <p class="text-meta text-fg-2 tabular-nums">Stayed {span(visit.minutes)}</p>
            {/if}
          </div>
          <div class="flex flex-wrap items-center gap-2 max-lg:col-span-full max-lg:row-start-2">
            {#if visit.arrival_event}
              <a class="btn-sm" href="/events/{visit.arrival_event}">Arrival</a>
            {/if}
            {#if visit.departure_event}
              <a class="btn-sm" href="/events/{visit.departure_event}">Departure</a>
            {/if}
            <VisitActions {visit} onchange={(v) => list.replace(v)} />
          </div>
          <button
            type="button"
            class="btn-sm btn-ghost btn-icon self-start max-lg:col-start-3 max-lg:row-start-1 lg:self-center"
            aria-label="Delete the visit of {visit.subject}, {house.clock.when(visit.arrived_at)}"
            title="Delete this visit"
            onclick={() => (removing = visit)}
          >
            <Icon name="trash-2" size={14} />
          </button>
        </li>
      {/each}
    </ul>
    {#if list.next}
      <div class="py-4 text-center">
        <button type="button" class="btn" disabled={list.more} onclick={list.loadMore}>
          Older visits
        </button>
      </div>
    {/if}
  {/if}
</PageShell>

{#if removing}
  {const visit = $derived(removing)}
  <ConfirmDialog
    title="Delete this visit?"
    message="{visit.subject}, {house.clock.when(visit.arrived_at)}. The clips stay."
    onconfirm={() => remove(visit)}
    oncancel={() => (removing = undefined)}
  />
{/if}
