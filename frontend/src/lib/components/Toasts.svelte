<script lang="ts">
  import { toast } from '#lib/stores/toast.svelte.js';
  import Icon from './ui/Icon.svelte';

  const TONE = { success: 'chip-success', error: 'chip-danger', info: 'chip-accent' };
  let box = $state<HTMLDivElement>();

  // A popover sits in the top layer, so a new toast shows above an open dialog.
  $effect(() => {
    if (!box || !toast.items.length) return;
    box.hidePopover();
    box.showPopover();
  });
</script>

<div
  bind:this={box}
  popover="manual"
  role="region"
  aria-label="Notifications"
  class="pointer-events-none fixed top-auto right-4 bottom-20 left-auto md:bottom-4 m-0 w-80 max-w-[90vw] space-y-2 overflow-visible border-0 bg-transparent p-0 text-fg-1"
>
  {#each toast.items as item (item.id)}
    <div class="pointer-events-auto rounded-control bg-surface-3 shadow-e3">
      <div class="chip {TONE[item.kind]} flex w-full items-start gap-2 p-2 whitespace-normal">
        <span class="grow text-body break-words">{item.text}</span>
        {#if item.action}
          <button
            type="button"
            class="btn-sm"
            onclick={() => {
              item.action?.run();
              toast.dismiss(item.id);
            }}
          >
            {item.action.label}
          </button>
        {/if}
        <button
          type="button"
          class="btn-sm btn-ghost btn-icon"
          aria-label="Dismiss"
          onclick={() => toast.dismiss(item.id)}
        >
          <Icon name="x" size={14} />
        </button>
      </div>
    </div>
  {/each}
</div>
