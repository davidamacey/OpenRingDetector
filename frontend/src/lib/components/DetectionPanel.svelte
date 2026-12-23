<!-- One thing in a picture: what it is, whose it is, and where else it was seen. -->
<script lang="ts">
  import {
    api,
    media,
    unwrap,
    type Detection,
    type Similar,
    type Subject,
  } from '#lib/api/client.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import EventCard from './EventCard.svelte';
  import Modal from './Modal.svelte';
  import SubjectForm from './SubjectForm.svelte';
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
  const choices = $derived(
    (subjects.data ?? []).filter(
      (s) => s.kind === detection.teachable && s.uuid !== detection.subject_uuid
    )
  );
  // Read again for each box, so a vehicle or person named on another box is offered.
  $effect(() => {
    void detection.uuid;
    void subjects.load();
  });

  const what = $derived(detection.label.charAt(0).toUpperCase() + detection.label.slice(1));
  const thing = $derived(detection.teachable === 'person' ? 'person' : 'vehicle');

  async function teach(subject: { uuid: string; name: string }, positive: boolean) {
    busy = true;
    try {
      const { matches } = await unwrap(
        api.POST('/api/subjects/{uuid}/examples', {
          params: { path: { uuid: subject.uuid } },
          body: { detection: detection.uuid, positive },
        })
      );
      toast.success(
        positive
          ? `Learned ${subject.name}. Found in ${matches} picture${matches === 1 ? '' : 's'} so far; visits start from its next arrival.`
          : `Learned that this is not ${subject.name}.`
      );
      onchange();
    } catch (err) {
      toast.error((err as Error).message);
    }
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

  async function named(subject: Subject) {
    await teach(subject, true);
    naming = false;
    await subjects.load();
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
      <h2 class="text-title font-semibold">
        {detection.subject ?? what}
      </h2>
      <p class="text-meta text-fg-2">
        {what}, {Math.round(detection.score * 100)}% sure
      </p>
      {#if detection.plate}
        <p class="text-meta text-fg-2">Plate <span class="font-mono">{detection.plate}</span></p>
      {/if}
      {#if detection.subject_score !== null}
        <p class="text-meta text-fg-2">{Math.round(detection.subject_score * 100)}% alike</p>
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
    {#if detection.subject_uuid && detection.subject}
      <button
        type="button"
        class="btn-sm"
        disabled={busy}
        onclick={() => teach({ uuid: detection.subject_uuid!, name: detection.subject! }, true)}
      >
        <Icon name="check" size={14} /> Correct
      </button>
      <button
        type="button"
        class="btn-sm"
        disabled={busy}
        onclick={() => teach({ uuid: detection.subject_uuid!, name: detection.subject! }, false)}
      >
        <Icon name="x" size={14} /> Not {detection.subject}
      </button>
    {/if}
    {#if detection.teachable}
      {#each choices as subject (subject.uuid)}
        <button type="button" class="btn-sm" disabled={busy} onclick={() => teach(subject, true)}>
          <Icon name="tag" size={14} /> This is {subject.name}
        </button>
      {/each}
      <button
        type="button"
        class="btn-sm {detection.subject ? '' : 'btn-primary'}"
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
  <Modal title="Name this {thing}" onclose={() => (naming = false)}>
    <SubjectForm
      kind={detection.teachable ?? 'vehicle'}
      saveLabel="Save and learn"
      onsaved={named}
      oncancel={() => (naming = false)}
    />
  </Modal>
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
