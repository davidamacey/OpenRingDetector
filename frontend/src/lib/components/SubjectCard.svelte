<!-- A vehicle or person the monitor knows, shown by its newest example. -->
<script lang="ts">
  import { api, media, unwrap, type Subject } from '#lib/api/client.js';
  import { money } from '#lib/format.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import Thumb from './Thumb.svelte';
  import Icon from './ui/Icon.svelte';

  let {
    subject,
    onexamples,
    onedit,
    onremove,
  }: {
    subject: Subject;
    onexamples: () => void;
    onedit: () => void;
    onremove: () => void;
  } = $props();

  const examples = new Resource(() =>
    unwrap(api.GET('/api/subjects/{uuid}/examples', { params: { path: { uuid: subject.uuid } } }))
  );
  $effect(() => {
    if (subject.examples) void examples.load();
  });
  const face = $derived(
    subject.examples ? examples.data?.find((e) => e.positive && e.has_crop) : undefined
  );
</script>

<article class="surface flex flex-col overflow-hidden">
  <a
    href="/timeline?subject={subject.uuid}"
    class="relative block focus-visible:-outline-offset-2"
    aria-label="Clips with {subject.name}"
  >
    <Thumb
      src={face && media.example(face.uuid)}
      icon={subject.kind === 'vehicle' ? 'car' : 'user'}
      whole={subject.kind === 'person'}
      class="aspect-video"
    />
    {#if subject.here_since}
      <span class="absolute top-2 left-2 rounded-chip bg-surface-0">
        <span class="chip chip-success">There now</span>
      </span>
    {/if}
  </a>
  <div class="flex flex-1 flex-col gap-3 p-4">
    <div>
      <h2 class="text-title font-semibold break-words">{subject.name}</h2>
      <p class="text-meta text-fg-2">
        {subject.description || (subject.kind === 'vehicle' ? 'Vehicle' : 'Person')}
      </p>
    </div>
    <dl class="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-meta">
      <dt class="text-fg-3">Last seen</dt>
      <dd>{subject.last_seen_at ? house.clock.when(subject.last_seen_at) : 'Never'}</dd>
      <dt class="text-fg-3">Alerts</dt>
      <dd>
        {[subject.notify_arrival && 'Arrival', subject.notify_departure && 'Departure']
          .filter(Boolean)
          .join(', ') || 'None'}
      </dd>
      {#if subject.pay_on_departure}
        <dt class="text-fg-3">Pay</dt>
        <dd>{money(subject.pay_amount) || 'Yes'} after each visit</dd>
      {/if}
      {#if subject.plate}
        <dt class="text-fg-3">Plate</dt>
        <dd class="font-mono">{subject.plate}</dd>
      {/if}
    </dl>
    <div class="mt-auto flex items-center gap-2">
      <a class="btn-sm" href="/timeline?subject={subject.uuid}">Clips</a>
      <button type="button" class="btn-sm" onclick={onexamples}>
        {subject.examples} example{subject.examples === 1 ? '' : 's'}
      </button>
      <button type="button" class="btn-sm" aria-label="Edit {subject.name}" onclick={onedit}>
        Edit
      </button>
      <button
        type="button"
        class="btn-sm btn-ghost btn-icon ml-auto"
        aria-label="Delete {subject.name}"
        title="Delete"
        onclick={onremove}
      >
        <Icon name="trash-2" size={14} />
      </button>
    </div>
  </div>
</article>
