<script lang="ts">
  import { api, unwrap, type Visit } from '#lib/api/client.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Segmented from '#lib/components/ui/Segmented.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import VisitActions from '#lib/components/VisitActions.svelte';
  import { money, span } from '#lib/format.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';

  let filter = $state('');
  let items = $state.raw<Visit[]>();
  let next = $state<string | null>(null);
  let error = $state('');
  let removing = $state<Visit>();

  async function load(cursor?: string) {
    try {
      const query = { unpaid: filter === 'unpaid', cursor, limit: 40 };
      const result = await unwrap(api.GET('/api/visits', { params: { query } }));
      items = cursor ? [...(items ?? []), ...result.items] : result.items;
      next = result.next;
      error = '';
    } catch (err) {
      error = (err as Error).message;
    }
  }
  $effect(() => {
    void filter;
    void load();
  });

  async function remove(visit: Visit) {
    removing = undefined;
    try {
      const params = { path: { uuid: visit.uuid } };
      await unwrap(api.DELETE('/api/visits/{uuid}', { params }));
      toast.success('Visit deleted');
      await load();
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
</script>

<PageShell title="Visits">
  <PageHeader title="Visits" description="When the vehicles and people you know came and went.">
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

  {#if error}<div class="mb-4"><ErrorState message={error} onretry={() => load()} /></div>{/if}
  {#if !items}
    {#if !error}<Skeleton count={3} height="h-20" />{/if}
  {:else if !items.length}
    <EmptyState
      icon="wallet"
      title={filter ? 'Everything is paid' : 'No visits yet'}
      description={filter
        ? undefined
        : 'A visit starts when a vehicle or person you named shows up in a clip.'}
    />
  {:else}
    <ul class="surface divide-y divide-line">
      {#each items as visit (visit.uuid)}
        <li class="flex flex-wrap items-center gap-x-4 gap-y-2 p-3">
          <div class="min-w-48 flex-1">
            <p class="text-body font-medium">{visit.subject}</p>
            <p class="text-meta text-fg-2">
              {house.clock.when(visit.arrived_at)}
              {#if visit.departed_at}
                {visit.departure_reason === 'gone' || visit.departure_reason === 'timeout'
                  ? ', last seen'
                  : 'to'}
                {house.clock.time(visit.departed_at)}
              {/if}
            </p>
          </div>
          <p class="w-24 text-body tabular-nums">{span(visit.minutes)}</p>
          <div class="flex w-40 flex-wrap gap-1">
            {#if !visit.departed_at}
              <span class="chip chip-success">There now</span>
            {:else if visit.paid_at}
              <span class="chip chip-success">
                <Icon name="check" size={12} /> Paid {money(visit.amount)}
              </span>
            {:else if visit.payment_due}
              <span class="chip chip-warn">To pay {money(visit.amount)}</span>
            {:else if visit.departure_reason}
              <span class="chip">{ENDED[visit.departure_reason]}</span>
            {/if}
          </div>
          <div class="flex flex-wrap items-center gap-2">
            {#if visit.arrival_event}
              <a class="btn-sm" href="/events/{visit.arrival_event}">Arrival</a>
            {/if}
            {#if visit.departure_event}
              <a class="btn-sm" href="/events/{visit.departure_event}">Departure</a>
            {/if}
            <VisitActions {visit} onchange={() => load()} />
            <button
              type="button"
              class="btn-sm btn-ghost btn-icon"
              aria-label="Delete this visit"
              title="Delete this visit"
              onclick={() => (removing = visit)}
            >
              <Icon name="trash-2" size={14} />
            </button>
          </div>
        </li>
      {/each}
    </ul>
    {#if next}
      <div class="py-4 text-center">
        <button type="button" class="btn" onclick={() => load(next ?? undefined)}>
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
