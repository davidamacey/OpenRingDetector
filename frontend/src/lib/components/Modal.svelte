<!--
  The native <dialog> gives focus trapping and Escape.
  https://developer.mozilla.org/en-US/docs/Web/HTML/Element/dialog
  `side` turns it into a right-hand drawer; `wide` gives a picture room.
-->
<script lang="ts">
  import type { Snippet } from 'svelte';
  import Announcer from './Announcer.svelte';
  import Icon from './ui/Icon.svelte';

  let {
    title,
    side = false,
    wide = false,
    onclose,
    children,
  }: {
    title: string;
    side?: boolean;
    wide?: boolean;
    onclose: () => void;
    children: Snippet;
  } = $props();

  // A drag that selects text and ends on the backdrop is not a click on it.
  let pressedOutside = false;

  function open(node: HTMLDialogElement) {
    const opener = document.activeElement as HTMLElement | null;
    node.showModal();
    // Svelte removes the node before this runs, so the dialog cannot return focus itself.
    return () => {
      node.close();
      if (opener?.isConnected) opener.focus();
    };
  }
</script>

<dialog
  {@attach open}
  aria-label={title}
  class="overscroll-contain border border-line-strong bg-surface-1 p-0 text-fg-1 shadow-e3 backdrop:bg-backdrop {side
    ? 'mr-0 ml-auto h-dvh max-h-dvh w-full max-w-lg'
    : 'm-auto max-h-[90dvh] w-[calc(100%-2rem)] rounded-modal'} {side
    ? ''
    : wide
      ? 'max-w-3xl'
      : 'max-w-lg'}"
  oncancel={(e) => {
    e.preventDefault();
    onclose();
  }}
  onclose={(e) => {
    // A second Escape closes a dialog even when `cancel` is prevented.
    if (e.currentTarget.isConnected) onclose();
  }}
  onpointerdown={(e) => (pressedOutside = e.target === e.currentTarget)}
  onclick={(e) => {
    if (pressedOutside && e.target === e.currentTarget) onclose();
  }}
>
  <div class="min-h-full p-4">
    <div class="mb-3 flex items-center justify-between gap-2">
      <h2 class="min-w-0 truncate text-title font-semibold">{title}</h2>
      <button type="button" class="btn-sm btn-ghost btn-icon" aria-label="Close" onclick={onclose}>
        <Icon name="x" />
      </button>
    </div>
    {@render children()}
    <Announcer />
  </div>
</dialog>
