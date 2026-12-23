<!-- A picture that gives way to an icon when there is none, or it is no longer stored. -->
<script lang="ts">
  import Icon from './ui/Icon.svelte';
  import type { IconName } from './ui/iconRegistry';

  let {
    src,
    alt = '',
    icon,
    whole = false,
    class: className = '',
  }: {
    src?: string;
    /** Empty when the text beside the picture already says it. */
    alt?: string;
    icon: IconName;
    /** Show all of the picture instead of filling the box. */
    whole?: boolean;
    class?: string;
  } = $props();
  let broken = $state<string>();
</script>

<div class="grid place-items-center overflow-hidden bg-surface-2 text-fg-3 {className}">
  {#if src && src !== broken}
    <img
      {src}
      {alt}
      loading="lazy"
      decoding="async"
      class="size-full {whole ? 'object-contain' : 'object-cover'}"
      onerror={() => (broken = src)}
    />
  {:else}
    <Icon name={icon} size={24} />
  {/if}
</div>
