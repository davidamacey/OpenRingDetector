<!--
  A one-of-N switch: a radiogroup of buttons with the radio keyboard pattern, from Cropwright.
  https://www.w3.org/WAI/ARIA/apg/patterns/radio/
-->
<script lang="ts">
  import { centre } from '#lib/scroll.js';

  export interface SegmentOption {
    value: string;
    label: string;
    disabled?: boolean;
  }

  let {
    options,
    value,
    label,
    onchange,
    showLabel = false,
  }: {
    options: SegmentOption[];
    value: string;
    label: string;
    onchange: (value: string) => void;
    showLabel?: boolean;
  } = $props();
  const labelId = $props.id();

  let box = $state<HTMLDivElement>();
  $effect(() => centre(box?.querySelector<HTMLElement>(`[data-value="${value}"]`)));

  function onkeydown(e: KeyboardEvent) {
    const enabled = options.filter((o) => !o.disabled);
    const at = enabled.findIndex((o) => o.value === value);
    const next = {
      ArrowRight: (at + 1) % enabled.length,
      ArrowLeft: (at - 1 + enabled.length) % enabled.length,
      Home: 0,
      End: enabled.length - 1,
    }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    const target = enabled[next].value;
    onchange(target);
    const host = e.currentTarget as HTMLElement;
    queueMicrotask(() => host.querySelector<HTMLElement>(`[data-value="${target}"]`)?.focus());
  }
</script>

<div class={showLabel ? 'inline-flex flex-wrap items-center gap-x-2 gap-y-1' : 'contents'}>
  {#if showLabel}
    <span id={labelId} class="text-meta font-medium text-fg-2">{label}</span>
  {/if}
  <div
    bind:this={box}
    class="relative inline-flex max-w-full gap-0.5 overflow-x-auto [scrollbar-width:none] self-start rounded-control border border-line-strong bg-surface-2 p-0.5"
    role="radiogroup"
    aria-label={showLabel ? undefined : label}
    aria-labelledby={showLabel ? labelId : undefined}
    tabindex="-1"
    {onkeydown}
  >
    {#each options as o (o.value)}
      <button
        type="button"
        role="radio"
        data-value={o.value}
        aria-checked={o.value === value}
        tabindex={o.value === value ? 0 : -1}
        disabled={o.disabled}
        class="inline-flex h-7 shrink-0 items-center justify-center rounded-chip px-2.5 text-control whitespace-nowrap disabled:opacity-50 focus-visible:-outline-offset-2 max-md:h-11 max-md:min-w-11 pointer-coarse:h-11 pointer-coarse:min-w-11 {o.value ===
        value
          ? 'bg-accent-soft text-accent-text shadow-[inset_0_0_0_1px_var(--color-accent-line)]'
          : 'text-fg-2 hover:bg-surface-3 hover:text-fg-1'}"
        onclick={() => onchange(o.value)}
      >
        {o.label}
      </button>
    {/each}
  </div>
</div>
