<!-- The end-of-stay reports, the last ended first. The turnover can be marked paid here. -->
<script lang="ts">
  import { api, unwrap, type StayReport } from '#lib/api/client.js';
  import { Pager } from '#lib/pager.svelte.js';
  import { stayTitle } from '#lib/stayReport.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import EmptyState from '../ui/EmptyState.svelte';
  import ErrorState from '../ui/ErrorState.svelte';
  import Skeleton from '../ui/Skeleton.svelte';
  import VisitRow from './VisitRow.svelte';

  const list = new Pager<StayReport>(
    (cursor, limit) => unwrap(api.GET('/api/stays', { params: { query: { cursor, limit } } })),
    10
  );
  $effect(() => {
    void list.load();
  });
</script>

{#if list.error}<div class="mb-4">
    <ErrorState message={list.error} onretry={list.retry} />
  </div>{/if}
{#if !list.items}
  {#if !list.error}<Skeleton shape="rows" />{/if}
{:else if !list.items.length}
  <EmptyState
    icon="user"
    title="No stay has ended yet"
    description="When guests or the owner leave, the report of their stay shows here."
  />
{:else}
  <div class="grid gap-4">
    {#each list.items as stay (stay.uuid)}
      <section class="surface grid gap-2 p-4" aria-labelledby="stay-{stay.uuid}">
        <h2 id="stay-{stay.uuid}" class="text-title font-semibold">
          {stayTitle(stay, house.clock)}
        </h2>
        {#if stay.text}<p class="text-body">{stay.text}</p>{/if}
        {#if stay.facts}<p class="text-meta text-fg-2">{stay.facts}</p>{/if}
        <h3 class="text-meta font-medium text-fg-2">Turnover</h3>
        {#if stay.turnover.length}
          <ul class="divide-y divide-line">
            {#each stay.turnover as visit (visit.uuid)}
              <VisitRow {visit} onchange={() => list.refresh()} />
            {/each}
          </ul>
        {:else}
          <p class="text-body text-fg-2">No paid visit after this stay.</p>
        {/if}
      </section>
    {/each}
  </div>
  {#if list.next}
    <div class="py-4 text-center">
      <button type="button" class="btn" disabled={list.more} onclick={list.loadMore}>
        Older stays
      </button>
    </div>
  {/if}
{/if}
