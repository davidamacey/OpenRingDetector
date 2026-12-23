<script lang="ts">
  import { system } from '#lib/stores/house.svelte.js';
  import Modal from '../Modal.svelte';
  import Icon from '../ui/Icon.svelte';
  import Segmented from '../ui/Segmented.svelte';

  let { onclose }: { onclose: () => void } = $props();

  const THEMES: { value: ThemeChoice; label: string }[] = [
    { value: 'system', label: 'System' },
    { value: 'light', label: 'Light' },
    { value: 'dark', label: 'Dark' },
  ];
  let theme = $state(window.theme.read());

  function choose(value: string) {
    theme = value as ThemeChoice;
    window.theme.choose(theme);
  }

  const CREDITS = [
    ['Ring access', 'python-ring-doorbell'],
    ['Object detection', 'Ultralytics YOLO26s (AGPL-3.0)'],
    ['Pictures and words', 'OpenAI CLIP ViT-B/32 (MIT)'],
    ['Licence plates', 'fast-alpr (MIT)'],
    ['Interface', 'Cropwright and OpenSpeakers design system (AGPL-3.0)'],
  ];
</script>

<Modal title="About OpenRingDetector" {onclose}>
  <p class="text-body text-fg-2">
    Watches Ring cameras for the people, vehicles, animals and weather you care about. Clips are
    analysed on your own machine. Version {system.data?.version ?? ''}, AGPL-3.0.
  </p>
  <div class="mt-3">
    <Segmented label="Theme" showLabel options={THEMES} value={theme} onchange={choose} />
  </div>
  <dl class="mt-3 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-meta">
    {#each CREDITS as [what, who] (what)}
      <dt class="text-fg-3">{what}</dt>
      <dd>{who}</dd>
    {/each}
  </dl>
  <div class="mt-4 flex flex-wrap gap-2">
    <a class="btn" href="/system/how" onclick={onclose}>
      <Icon name="scan-search" size={14} /> How it works
    </a>
    <a
      class="btn"
      href="https://github.com/davidamacey/OpenRingDetector"
      target="_blank"
      rel="noopener"
    >
      <Icon name="external-link" size={14} /> Source code
    </a>
    <a class="btn" href="/api/docs" target="_blank" rel="noopener">API docs</a>
  </div>
</Modal>
