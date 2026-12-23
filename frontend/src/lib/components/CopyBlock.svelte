<script lang="ts">
  import { toast } from '#lib/stores/toast.svelte.js';
  import Icon from './ui/Icon.svelte';

  let { label, text }: { label: string; text: string } = $props();

  async function copy() {
    try {
      // Undefined over plain HTTP on a LAN address (not a secure context).
      await navigator.clipboard.writeText(text);
      toast.success('Copied');
    } catch {
      toast.info('Copying needs HTTPS or localhost; select the text instead.');
    }
  }
</script>

<div>
  <div class="mb-1 flex items-center justify-between">
    <span class="label mb-0">{label}</span>
    <button type="button" class="btn-sm btn-ghost" onclick={copy}>
      <Icon name="copy" size={14} /> Copy
    </button>
  </div>
  <!-- Wraps rather than scrolls, so nothing is out of the keyboard's reach. -->
  <pre
    class="break-all whitespace-pre-wrap rounded-control border border-line bg-surface-0 p-3 text-meta select-all">{text}</pre>
</div>
