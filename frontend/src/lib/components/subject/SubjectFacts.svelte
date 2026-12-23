<!-- The figures at a glance: last seen, visits this week and month, what is still to pay. -->
<script lang="ts">
  import type { SubjectDetail } from '#lib/api/client.js';
  import { ago, money } from '#lib/format.js';
  import { house } from '#lib/stores/clock.svelte.js';

  let { subject, week }: { subject: SubjectDetail; week: number } = $props();
  // Past a month "1191 days ago" says less than the date.
  const MONTH = 30 * 86_400_000;
  const owed = $derived(Number(subject.unpaid_total));
</script>

<dl class="grid grid-cols-2 gap-2 sm:grid-cols-4 sm:gap-3">
  <div class="surface min-w-0 p-3 sm:p-4">
    <dt class="text-meta text-fg-2">Last seen</dt>
    {#if subject.last_seen_at}
      {#if Date.now() - Date.parse(subject.last_seen_at) < MONTH}
        <dd class="text-h1 font-semibold">{ago(subject.last_seen_at)}</dd>
        <dd class="text-meta text-fg-2">{house.clock.when(subject.last_seen_at)}</dd>
      {:else}
        <dd class="text-title font-semibold">{house.clock.when(subject.last_seen_at)}</dd>
      {/if}
    {:else}
      <dd class="text-h1 font-semibold">Not yet</dd>
    {/if}
  </div>
  <div class="surface min-w-0 p-3 sm:p-4">
    <dt class="text-meta text-fg-2">Visits this week</dt>
    <dd class="text-h1 font-semibold tabular-nums">{week}</dd>
  </div>
  <div class="surface min-w-0 p-3 sm:p-4">
    <dt class="text-meta text-fg-2">Visits this month</dt>
    <dd class="text-h1 font-semibold tabular-nums">{subject.visits_this_month}</dd>
  </div>
  <div class="surface min-w-0 p-3 sm:p-4">
    <dt class="text-meta text-fg-2">To pay</dt>
    <dd class="text-h1 font-semibold tabular-nums {subject.unpaid_visits ? 'text-warn-text' : ''}">
      {owed ? money(owed) : subject.unpaid_visits ? 'Amount not set' : 'Nothing'}
    </dd>
    {#if subject.unpaid_visits}
      <dd class="text-meta text-fg-2">
        For {subject.unpaid_visits} visit{subject.unpaid_visits === 1 ? '' : 's'}
      </dd>
    {/if}
  </div>
</dl>
