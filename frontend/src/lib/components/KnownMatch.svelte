<!-- A box the monitor recognised: said plainly; correcting it is a side door. -->
<script lang="ts">
  import { media, type Detection, type Subject } from '#lib/api/client.js';
  import { likelihood, statement } from '#lib/known.js';
  import { teach } from '#lib/teach.js';
  import NameNew from './NameNew.svelte';
  import Thumb from './Thumb.svelte';
  import Icon from './ui/Icon.svelte';

  let {
    detection,
    subject,
    onchange,
    onclose,
  }: {
    detection: Detection;
    subject?: Subject;
    onchange: () => void;
    onclose?: () => void;
  } = $props();

  const uuid = $derived(detection.subject_uuid ?? '');
  const name = $derived(detection.subject ?? '');

  let wrong = $state(false);
  let naming = $state(false);
  let busy = $state(false);
  $effect(() => {
    void detection.uuid;
    wrong = false;
  });

  async function say(positive: boolean) {
    busy = true;
    if (await teach({ uuid, name }, detection.uuid, positive)) onchange();
    busy = false;
    wrong = false;
  }
</script>

<section class="surface p-4" aria-label={name}>
  <div class="flex items-start gap-3">
    <Thumb
      src={media.crop(detection.uuid)}
      icon={detection.teachable === 'person' ? 'user' : 'car'}
      whole
      class="h-20 w-28 shrink-0 rounded-control"
    />
    <div class="min-w-0 flex-1">
      <p class="chip chip-success mb-1"><Icon name="check" size={12} /> Known</p>
      <h2 class="text-title font-semibold">{statement(detection, subject)}</h2>
      {#if detection.subject_score !== null}
        <p
          class="text-meta text-fg-2"
          title="{Math.round(detection.subject_score * 100)}% alike its examples"
        >
          {likelihood(detection.subject_score)}
        </p>
      {/if}
    </div>
    {#if onclose}
      <button type="button" class="btn-sm btn-ghost btn-icon" aria-label="Close" onclick={onclose}>
        <Icon name="x" size={14} />
      </button>
    {/if}
  </div>

  <div class="mt-3 flex flex-wrap items-center gap-2">
    <a class="btn-sm" href="/known/{uuid}">
      {name}
      <Icon name="chevron-right" size={14} />
    </a>
    <button
      type="button"
      class="btn-sm btn-ghost ml-auto"
      aria-expanded={wrong}
      onclick={() => (wrong = !wrong)}
    >
      Wrong?
    </button>
  </div>
  {#if wrong}
    <div class="mt-3 flex flex-wrap gap-2 border-t border-line pt-3">
      <button type="button" class="btn-sm" disabled={busy} onclick={() => say(true)}>
        <Icon name="check" size={14} /> Correct
      </button>
      <button type="button" class="btn-sm" disabled={busy} onclick={() => say(false)}>
        <Icon name="x" size={14} /> Not {name}
      </button>
      {#if detection.teachable}
        <button type="button" class="btn-sm" disabled={busy} onclick={() => (naming = true)}>
          <Icon name="plus" size={14} />
          {detection.teachable === 'person' ? 'Someone new' : 'A new vehicle'}
        </button>
      {/if}
    </div>
  {/if}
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
