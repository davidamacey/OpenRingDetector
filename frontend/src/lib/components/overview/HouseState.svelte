<!-- Who has the house, why it says so, and setting it by hand. -->
<script lang="ts">
  import { api, unwrap } from '#lib/api/client.js';
  import { HOUSE_OPTIONS, houseChoice, houseName, houseWhy, type House } from '#lib/stay.js';
  import { house as time } from '#lib/stores/clock.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import Segmented from '../ui/Segmented.svelte';

  let { house, onchange }: { house: House; onchange: () => Promise<void> } = $props();
  let busy = $state(false);

  async function set(value: string) {
    const state = HOUSE_OPTIONS.find((o) => o.value === value)?.value;
    if (!state || busy) return;
    busy = true;
    try {
      await unwrap(api.PUT('/api/house', { body: { state } }));
      await onchange();
    } catch (err) {
      toast.error((err as Error).message);
    }
    busy = false;
  }
</script>

<div
  class="mb-3 flex flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-line pb-3"
>
  <p class="min-w-40 flex-1 text-body">
    <span class="font-medium">{houseName(house)}</span>
    <span class="block text-meta text-fg-2">{houseWhy(house, time.clock)}</span>
  </p>
  <Segmented
    label="Who has the house"
    options={HOUSE_OPTIONS}
    value={houseChoice(house)}
    onchange={set}
  />
</div>
