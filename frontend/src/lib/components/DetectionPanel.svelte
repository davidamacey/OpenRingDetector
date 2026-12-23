<!-- One unnamed thing in a picture: what it is, naming it, and where else it was seen. -->
<script lang="ts">
  import { api, media, unwrap, type Detection, type Similar } from '#lib/api/client.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import { teach } from '#lib/teach.js';
  import EventCard from './EventCard.svelte';
  import Modal from './Modal.svelte';
  import NameNew from './NameNew.svelte';
  import EmptyState from './ui/EmptyState.svelte';
  import Icon from './ui/Icon.svelte';

  let {
    detection,
    onclose,
    onchange,
  }: { detection: Detection; onclose: () => void; onchange: () => void } = $props();

  let naming = $state(false);
  let busy = $state(false);
  let similar = $state.raw<Similar[]>();
  const subjects = new Resource(() => unwrap(api.GET('/api/subjects')));
  const choices = $derived((subjects.data ?? []).filter((s) => s.kind === detection.teachable));
  // Read again for each box, so a vehicle or person named on another box is offered.
  $effect(() => {
    void detection.uuid;
    void subjects.load();
  });

  const what = $derived(detection.label.charAt(0).toUpperCase() + detection.label.slice(1));
  const thing = $derived(detection.teachable === 'person' ? 'person' : 'vehicle');

  async function learn(subject: { uuid: string; name: string }) {
    busy = true;
    if (await teach(subject, detection.uuid, true)) onchange();
    busy = false;
  }

  async function findSimilar() {
    busy = true;
    try {
      const params = { path: { uuid: detection.uuid } };
      similar = await unwrap(api.GET('/api/detections/{uuid}/similar', { params }));
    } catch (err) {
      toast.error((err as Error).message);
    }
    busy = false;
  }
</script>

<section class="surface p-4" aria-label="Selected {detection.label}">
  <div class="flex items-start gap-3">
    <img
      src={media.crop(detection.uuid)}
      alt="The selected {detection.label}"
      class="h-24 max-w-40 min-w-16 rounded-control bg-surface-2 object-contain"
    />
    <div class="min-w-0 flex-1">
      <h2 class="text-title font-semibold">{what}</h2>
      <p class="text-meta text-fg-2">
        {detection.teachable ? 'Not named yet, ' : ''}{Math.round(detection.score * 100)}% sure it
        is a {detection.label}
      </p>
      {#if detection.plate}
        <p class="text-meta text-fg-2">Plate <span class="font-mono">{detection.plate}</span></p>
      {/if}
    </div>
    <button type="button" class="btn-sm btn-ghost btn-icon" aria-label="Close" onclick={onclose}>
      <Icon name="x" size={14} />
    </button>
  </div>

  {#if subjects.error}
    <p class="mt-3 text-meta text-danger-text" role="alert">
      The known list cannot be read: {subjects.error}
    </p>
  {/if}
  <div class="mt-3 flex flex-wrap gap-2">
    {#if detection.teachable}
      {#each choices as subject (subject.uuid)}
        <button type="button" class="btn-sm" disabled={busy} onclick={() => learn(subject)}>
          <Icon name="tag" size={14} /> This is {subject.name}
        </button>
      {/each}
      <button
        type="button"
        class="btn-sm btn-primary"
        disabled={busy}
        onclick={() => (naming = true)}
      >
        <Icon name="plus" size={14} />
        {thing === 'person' ? 'Someone new' : 'A new vehicle'}
      </button>
    {/if}
    <button type="button" class="btn-sm" disabled={busy} onclick={findSimilar}>
      <Icon name="scan-search" size={14} /> Find similar
    </button>
  </div>
</section>

{#if naming}
  <NameNew
    {detection}
    onclose={() => (naming = false)}
    onnamed={() => {
      naming = false;
      onchange();
    }}
  />
{/if}
{#if similar}
  <Modal title="Seen before" side onclose={() => (similar = undefined)}>
    <div class="grid gap-3">
      {#each similar as hit (hit.detection_uuid)}
        <EventCard event={hit.event} withDay note="{Math.round(hit.similarity * 100)}% alike" />
      {:else}
        <EmptyState icon="scan-search" title="Nothing like it in the other clips" />
      {/each}
    </div>
  </Modal>
{/if}
