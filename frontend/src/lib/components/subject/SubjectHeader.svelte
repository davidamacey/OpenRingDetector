<!-- Who it is, what it looks like, and what happens when it comes and goes. -->
<script lang="ts">
  import { media, type Example, type SubjectDetail } from '#lib/api/client.js';
  import { money } from '#lib/format.js';
  import { onArrival, onDeparture } from '#lib/known.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import Thumb from '../Thumb.svelte';
  import Icon from '../ui/Icon.svelte';

  let {
    subject,
    picture,
    onedit,
    onremove,
  }: {
    subject: SubjectDetail;
    picture?: Example;
    onedit: () => void;
    onremove: () => void;
  } = $props();
</script>

<header class="surface grid gap-4 overflow-hidden sm:grid-cols-[minmax(0,18rem)_1fr]">
  <Thumb
    src={picture && media.example(picture.uuid)}
    icon={subject.kind === 'vehicle' ? 'car' : 'user'}
    whole={subject.kind === 'person'}
    class="aspect-video sm:aspect-auto sm:min-h-44"
  />
  <div class="flex min-w-0 flex-col gap-3 p-4 sm:pl-0">
    <div class="flex flex-wrap items-start gap-x-3 gap-y-2">
      <div class="min-w-0 flex-1">
        <h1 class="text-h1 font-semibold break-words">{subject.name}</h1>
        <p class="text-body text-fg-2">
          {subject.description || (subject.kind === 'vehicle' ? 'Vehicle' : 'Person')}
          {#if subject.plate}, plate <span class="font-mono">{subject.plate}</span>{/if}
        </p>
      </div>
      {#if subject.here_since}
        <span class="chip chip-success">There since {house.clock.time(subject.here_since)}</span>
      {/if}
    </div>
    <dl class="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-meta">
      <dt class="text-fg-3">Arrives</dt>
      <dd>{onArrival(subject)}</dd>
      <dt class="text-fg-3">Leaves</dt>
      <dd>{onDeparture(subject)}</dd>
      {#if subject.pay_on_departure}
        <dt class="text-fg-3">Pay</dt>
        <dd>{subject.pay_amount ? `${money(subject.pay_amount)} a visit` : 'Amount not set'}</dd>
      {/if}
    </dl>
    <div class="mt-auto flex flex-wrap items-center gap-2">
      <button type="button" class="btn-sm" onclick={onedit}>
        <Icon name="pencil" size={14} /> Edit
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
</header>
