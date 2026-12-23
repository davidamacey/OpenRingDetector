<script lang="ts">
  import { api, unwrap } from '#lib/api/client.js';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import MonthCard from '#lib/components/wildlife/MonthCard.svelte';
  import SnowCard from '#lib/components/wildlife/SnowCard.svelte';
  import { Pager } from '#lib/pager.svelte.js';
  import type { SnowPicture, SnowReport, WildlifeMonth } from '#lib/wildlife.js';

  const months = new Pager<WildlifeMonth & { uuid: string }>(async (cursor, limit) => {
    const found = await unwrap(api.GET('/api/wildlife', { params: { query: { cursor, limit } } }));
    // A month is its own key.
    return { items: found.items.map((m) => ({ ...m, uuid: m.month })), next: found.next };
  }, 6);

  let report = $state.raw<SnowReport>();
  const mornings = new Pager<SnowPicture>(async (before, limit) => {
    report = await unwrap(api.GET('/api/snow', { params: { query: { before, limit } } }));
    return report;
  }, 14);

  $effect(() => {
    void months.load();
    void mornings.load();
  });
</script>

<PageShell title="Wildlife and snow" wide>
  <a
    href="/activity"
    class="mb-1 inline-flex min-h-8 items-center gap-1 text-body text-fg-2 hover:text-fg-1 max-md:min-h-11 pointer-coarse:min-h-11 md:mb-2"
  >
    <Icon name="arrow-left" size={14} /> Activity
  </a>
  <PageHeader
    title="Wildlife and snow"
    description="Wild animals by month. The clips shown here are the best of each month and are kept for good."
  />

  <div class="grid gap-6">
    {#if mornings.error}<ErrorState message={mornings.error} onretry={mornings.retry} />{/if}
    {#if report && mornings.items}
      <SnowCard
        report={{ ...report, items: mornings.items, next: mornings.next }}
        onolder={mornings.loadMore}
      />
    {/if}

    {#if months.error}<ErrorState message={months.error} onretry={months.retry} />{/if}
    {#if !months.items}
      {#if !months.error}<Skeleton shape="cards" count={6} />{/if}
    {:else if !months.items.length}
      <EmptyState
        icon="paw-print"
        title="No wild animals yet"
        description="Bears, deer and others appear here after the camera sees them."
      />
    {:else}
      {#each months.items as month (month.month)}<MonthCard {month} />{/each}
      {#if months.next}
        <div class="text-center">
          <button type="button" class="btn" disabled={months.more} onclick={months.loadMore}>
            Older months
          </button>
        </div>
      {/if}
    {/if}
  </div>
</PageShell>
