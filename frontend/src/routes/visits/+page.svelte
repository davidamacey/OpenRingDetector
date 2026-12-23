<script lang="ts">
  import { page } from '$app/state';
  import { api, unwrap, type Visit } from '#lib/api/client.js';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Segmented from '#lib/components/ui/Segmented.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import StayList from '#lib/components/visit/StayList.svelte';
  import VisitRow from '#lib/components/visit/VisitRow.svelte';
  import { Pager } from '#lib/pager.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { weekGroups } from '#lib/visit.js';

  // The report's alert opens the stays.
  let filter = $derived(page.url.searchParams.get('show') === 'stays' ? 'stays' : '');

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
  const weeks = $derived(items ? weekGroups(items, house.clock) : []);
  $effect(() => {
    if (filter !== 'stays') void list.load();
  });
</script>

{#snippet nameOne()}<a class="btn" href="/known">See who is known</a>{/snippet}

<PageShell title="Visits">
  <PageHeader
    title="Visits"
    description="Each stay of a vehicle or person you named, by week. Open one to see both pictures, its clips and its notes."
  >
    {#snippet actions()}
      <Segmented
        label="Show"
        options={[
          { value: '', label: 'All' },
          { value: 'unpaid', label: 'To pay' },
          { value: 'stays', label: 'Stays' },
        ]}
        value={filter}
        onchange={(value) => (filter = value)}
      />
      {#if items?.length && filter !== 'stays'}
        <a class="btn" href="/api/visits.csv{filter ? '?unpaid=true' : ''}" download>
          <Icon name="download" size={14} /> Download CSV
        </a>
      {/if}
    {/snippet}
  </PageHeader>

  {#if list.error && filter !== 'stays'}<div class="mb-4">
      <ErrorState message={list.error} onretry={list.retry} />
    </div>{/if}
  {#if filter === 'stays'}
    <StayList />
  {:else if !items}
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
    <div class="grid gap-5">
      {#each weeks as week (week.week)}
        <section aria-labelledby="week-{week.week}">
          <h2 id="week-{week.week}" class="mb-2 text-meta font-medium text-fg-2">
            {week.label}
          </h2>
          <ul class="surface divide-y divide-line overflow-hidden">
            {#each week.visits as visit (visit.uuid)}
              <VisitRow {visit} onchange={(v) => list.replace(v)} />
            {/each}
          </ul>
        </section>
      {/each}
    </div>
    {#if list.next}
      <div class="py-4 text-center">
        <button type="button" class="btn" disabled={list.more} onclick={list.loadMore}>
          Older visits
        </button>
      </div>
    {/if}
  {/if}
</PageShell>
