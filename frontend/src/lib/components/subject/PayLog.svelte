<!-- Every visit as a line of the pay log, by month with its totals; a line opens the visit. -->
<script lang="ts">
  import { api, unwrap, type Visit } from '#lib/api/client.js';
  import { money, span } from '#lib/format.js';
  import { Pager } from '#lib/pager.svelte.js';
  import { monthGroups, paySentence } from '#lib/patterns.js';
  import type { MonthTotal } from '#lib/visitData.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import ErrorState from '../ui/ErrorState.svelte';
  import Skeleton from '../ui/Skeleton.svelte';

  let { subject, name, totals }: { subject: string; name: string; totals: MonthTotal[] } = $props();

  const list = new Pager<Visit>(
    (cursor, limit) =>
      unwrap(api.GET('/api/visits', { params: { query: { subject, cursor, limit } } })),
    30
  );
  $effect(() => {
    void subject;
    void list.load();
  });
  const groups = $derived(list.items ? monthGroups(list.items, house.clock, totals) : []);
  const summary = $derived(paySentence(totals));

  function length(v: Visit): string {
    if (!v.departed_at) return 'Still here';
    return v.minutes ? span(v.minutes) : 'Seen once';
  }
</script>

<section aria-labelledby="paylog">
  <div class="mb-2 flex flex-wrap items-baseline justify-between gap-x-3">
    <h2 id="paylog" class="text-title font-semibold">Visits and pay</h2>
    {#if summary}<p class="text-meta text-fg-2">{summary}</p>{/if}
  </div>
  {#if list.error}
    <div class="mb-3"><ErrorState message={list.error} onretry={list.retry} /></div>
  {/if}
  {#if !list.items}
    {#if !list.error}<Skeleton shape="rows" />{/if}
  {:else if !list.items.length}
    <p class="surface p-4 text-body text-fg-2">Nothing to pay for {name} yet.</p>
  {:else}
    <div class="surface overflow-hidden">
      <table class="w-full text-body tabular-nums">
        <thead class="text-meta text-fg-2 max-sm:sr-only">
          <tr>
            <th scope="col" class="p-3 text-left font-medium">Visit</th>
            <th scope="col" class="p-3 text-left font-medium">Length</th>
            <th scope="col" class="p-3 text-right font-medium">Amount</th>
            <th scope="col" class="p-3 text-right font-medium">Paid</th>
          </tr>
        </thead>
        {#each groups as g (g.month)}
          <tbody>
            <tr class="border-t border-line bg-surface-2/50">
              <th scope="rowgroup" colspan="4" class="px-3 py-2 text-left text-meta font-medium">
                <span class="text-fg-1">{g.label}</span>
                <span class="text-fg-2">
                  · {g.count}
                  {g.count === 1 ? 'visit' : 'visits'}
                  {#if g.paid}· paid {money(g.paid)}{/if}
                  {#if g.owed}· <span class="text-warn-text">{money(g.owed)} to pay</span>{/if}
                </span>
              </th>
            </tr>
            {#each g.visits as v (v.uuid)}
              <tr class="relative border-t border-line hover:bg-surface-2/60">
                <td class="p-3">
                  <a
                    href="/visits/{v.uuid}"
                    class="after:absolute after:inset-0 after:content-[''] hover:underline"
                  >
                    {house.clock.date(v.arrived_at)}, {house.clock.time(v.arrived_at)}
                  </a>
                  <span class="block text-meta text-fg-2 sm:hidden">{length(v)}</span>
                </td>
                <td class="p-3 text-fg-2 max-sm:hidden">{length(v)}</td>
                <td class="p-3 text-right">{v.amount ? money(v.amount) : ''}</td>
                <td class="p-3 text-right text-meta">
                  {#if v.paid_at}
                    {house.clock.date(v.paid_at)}
                  {:else if v.payment_due}
                    <span class="chip chip-warn">To pay</span>
                  {:else}
                    <span class="text-fg-3">{v.from_history ? 'Record only' : 'Nothing due'}</span>
                  {/if}
                </td>
              </tr>
            {/each}
          </tbody>
        {/each}
      </table>
    </div>
    {#if list.next}
      <div class="py-3 text-center">
        <button type="button" class="btn" disabled={list.more} onclick={list.loadMore}>
          Older visits
        </button>
      </div>
    {/if}
  {/if}
</section>
