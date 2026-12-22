<script lang="ts">
  import Icon from './Icon.svelte';

  let { message, onretry }: { message: string; onretry?: () => void } = $props();
</script>

<div
  class="flex flex-wrap items-center gap-2 rounded-card border border-danger-line bg-danger-soft p-3"
  role="alert"
>
  <Icon name="triangle-alert" class="text-danger-text" />
  <p class="min-w-0 flex-1 text-body break-words">{message}</p>
  {#if onretry}
    <button type="button" class="btn-sm" onclick={onretry}>
      <Icon name="refresh-cw" size={14} /> Retry
    </button>
  {/if}
</div>
