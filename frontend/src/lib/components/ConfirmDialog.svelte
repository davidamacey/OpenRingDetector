<script lang="ts">
  import Modal from './Modal.svelte';

  let {
    title,
    message,
    confirmLabel = 'Delete',
    items = [],
    onconfirm,
    oncancel,
  }: {
    title: string;
    message: string;
    confirmLabel?: string;
    /** Names of what the action also touches. */
    items?: string[];
    onconfirm: () => void;
    oncancel: () => void;
  } = $props();
</script>

<Modal {title} onclose={oncancel}>
  <p class="text-body text-fg-2">{message}</p>
  {#if items.length}
    <ul class="mt-2 list-disc pl-5 text-meta text-fg-2">
      {#each items as item, i (i)}
        <li class="break-words">{item}</li>
      {/each}
    </ul>
  {/if}
  <div class="mt-4 flex justify-end gap-2">
    <button type="button" class="btn" onclick={oncancel}>Cancel</button>
    <button type="button" class="btn btn-danger" onclick={onconfirm}>{confirmLabel}</button>
  </div>
</Modal>
