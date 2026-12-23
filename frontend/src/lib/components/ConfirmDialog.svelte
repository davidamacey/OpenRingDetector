<script lang="ts">
  import Modal from './Modal.svelte';

  let {
    title,
    message,
    confirmLabel = 'Delete',
    onconfirm,
    oncancel,
  }: {
    title: string;
    message: string;
    confirmLabel?: string;
    onconfirm: () => void;
    oncancel: () => void;
  } = $props();
</script>

<Modal {title} onclose={oncancel}>
  <p class="text-body text-fg-2">{message}</p>
  <div class="mt-4 flex justify-end gap-2">
    <button type="button" class="btn" onclick={oncancel}>Cancel</button>
    <button type="button" class="btn btn-danger" onclick={onconfirm}>{confirmLabel}</button>
  </div>
</Modal>
