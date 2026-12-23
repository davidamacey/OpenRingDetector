<!-- What the visit costs, whether it is paid, and changing either. -->
<script lang="ts">
  import { api, unwrap, type Visit } from '#lib/api/client.js';
  import { money } from '#lib/format.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import Icon from '../ui/Icon.svelte';
  import VisitActions from '../VisitActions.svelte';

  let { visit, onchange }: { visit: Visit; onchange: (visit: Visit) => void } = $props();

  // What is typed, until the visit changes.
  let amount = $derived(visit.amount ?? '');
  let busy = $state(false);

  async function change(body: { amount?: string; paid?: boolean }, done: string) {
    busy = true;
    try {
      const params = { path: { uuid: visit.uuid } };
      onchange(await unwrap(api.PATCH('/api/visits/{uuid}', { params, body })));
      toast.success(done);
    } catch (err) {
      toast.error((err as Error).message);
    }
    busy = false;
  }

  function saveAmount(e: SubmitEvent) {
    e.preventDefault();
    if (amount !== '' && amount !== visit.amount)
      void change({ amount }, `Amount set to ${money(amount)}`);
  }
</script>

<section class="surface p-4" aria-labelledby="pay">
  <h2 id="pay" class="mb-2 text-title font-semibold">Pay</h2>
  <form class="flex items-end gap-2" onsubmit={saveAmount}>
    <div class="min-w-0 flex-1">
      <label class="label" for="amount">Amount for this visit</label>
      <input
        id="amount"
        class="input tabular-nums"
        type="number"
        inputmode="decimal"
        min="0"
        max="100000"
        step="0.01"
        placeholder="Not set"
        bind:value={
          () => amount,
          (v) => {
            amount = v === null || v === undefined ? '' : String(v);
          }
        }
      />
    </div>
    <button type="submit" class="btn" disabled={busy || amount === (visit.amount ?? '')}>
      Save
    </button>
  </form>

  <div class="mt-3 flex flex-wrap items-center gap-2 border-t border-line pt-3">
    {#if visit.paid_at}
      <p class="flex-1 text-body">
        <Icon name="check" size={14} class="inline text-success-text" />
        Paid {house.clock.date(visit.paid_at)}{visit.amount ? `, ${money(visit.amount)}` : ''}
      </p>
      <button
        type="button"
        class="btn-sm btn-ghost"
        disabled={busy}
        onclick={() => change({ paid: false }, 'Not paid')}
      >
        Undo
      </button>
    {:else}
      <p class="flex-1 text-body text-fg-2">
        {!visit.departed_at
          ? 'Paid after the visit ends.'
          : visit.payment_due
            ? 'Not paid yet.'
            : visit.from_history
              ? 'Found in old clips; nothing is owed unless you mark it paid.'
              : 'Nothing to pay for this visit.'}
      </p>
      {#if visit.departed_at}<VisitActions {visit} {onchange} />{/if}
    {/if}
  </div>
</section>
