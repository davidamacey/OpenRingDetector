<!-- Pay, mark as paid, or end a visit. Mark paid leads only when a payment is due. -->
<script lang="ts">
  import { api, unwrap, type Visit } from '#lib/api/client.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import Icon from './ui/Icon.svelte';

  let { visit, onchange }: { visit: Visit; onchange: (visit: Visit) => void } = $props();
  let busy = $state(false);

  async function change(body: { paid?: boolean; departed?: true }, done: string) {
    busy = true;
    const path = { uuid: visit.uuid };
    try {
      const changed = await unwrap(api.PATCH('/api/visits/{uuid}', { params: { path }, body }));
      toast.success(
        done,
        body.paid
          ? { label: 'Undo', run: () => void change({ paid: false }, 'Not paid') }
          : undefined
      );
      onchange(changed);
    } catch (err) {
      toast.error((err as Error).message);
    }
    busy = false;
  }
</script>

{#if !visit.departed_at}
  <button
    type="button"
    class="btn-sm"
    disabled={busy}
    onclick={() => change({ departed: true }, 'Visit ended')}
  >
    Has left
  </button>
{:else if (visit.payment_due || (visit.from_history && visit.pay_per_visit)) && !visit.paid_at}
  {#if visit.pay_url && visit.payment_due}
    <a class="btn-sm" href={visit.pay_url} target="_blank" rel="noopener">
      <Icon name="external-link" size={14} /> Pay
    </a>
  {/if}
  <button
    type="button"
    class="btn-sm {visit.payment_due ? 'btn-primary' : ''}"
    disabled={busy}
    onclick={() => change({ paid: true }, 'Marked as paid')}
  >
    <Icon name="check" size={14} /> Mark paid
  </button>
{/if}
