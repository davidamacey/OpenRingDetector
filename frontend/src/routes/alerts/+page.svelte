<script lang="ts">
  import { api, unwrap, type Watch } from '#lib/api/client.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import Modal from '#lib/components/Modal.svelte';
  import WatchForm from '#lib/components/WatchForm.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import type { IconName } from '#lib/components/ui/iconRegistry.js';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { ago } from '#lib/format.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { system } from '#lib/stores/house.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';

  const watches = new Resource(() => unwrap(api.GET('/api/watches')));
  const sent = new Resource(() => unwrap(api.GET('/api/notifications')));
  $effect(() => {
    void watches.load();
    return sent.poll(20);
  });

  let adding = $state(false);
  let editing = $state<Watch>();
  let removing = $state<Watch>();
  let testing = $state(false);

  const KIND: Record<Watch['kind'], IconName> = {
    object: 'scan-search',
    scene: 'image',
    incident: 'triangle-alert',
    ding: 'bell-ring',
  };
  const PRIORITY = { default: 'Normal', high: 'High', urgent: 'Urgent' };

  function explain(w: Watch): string {
    if (w.kind === 'incident')
      return system.data?.describer
        ? `A vision model reads every clip (${system.data.describer})`
        : 'Off until a vision model is set up';
    if (w.kind === 'ding') return 'Someone presses the button';
    const what = w.prompt ? w.prompt.replace(/^a photo of /, '') : w.label;
    return `${what}, at least ${Math.round(w.threshold * 100)}% sure`;
  }

  async function toggle(w: Watch) {
    const { name, kind, label, prompt, contrast, threshold, priority, channels, cooldown_minutes } =
      w;
    const body = {
      name, kind, label, prompt, contrast, threshold, priority, channels, cooldown_minutes,
      enabled: !w.enabled,
    }; // prettier-ignore
    try {
      await unwrap(api.PUT('/api/watches/{uuid}', { params: { path: { uuid: w.uuid } }, body }));
      await watches.load();
    } catch (err) {
      toast.error((err as Error).message);
    }
  }

  async function remove(w: Watch) {
    removing = undefined;
    try {
      await unwrap(api.DELETE('/api/watches/{uuid}', { params: { path: { uuid: w.uuid } } }));
      await watches.load();
    } catch (err) {
      toast.error((err as Error).message);
    }
  }

  async function test() {
    testing = true;
    try {
      const result = await unwrap(api.POST('/api/notifications/test'));
      const failed = Object.entries(result.errors);
      if (failed.length) toast.error(failed.map(([c, e]) => `${c}: ${e}`).join('. '));
      else if (result.sent.length) toast.success(`Sent by ${result.sent.join(' and ')}`);
      else toast.error('No channel is set up yet. See Setup.');
    } catch (err) {
      toast.error((err as Error).message);
    }
    testing = false;
  }

  function saved() {
    adding = false;
    editing = undefined;
    void watches.load();
  }
</script>

<PageShell title="Alerts">
  <PageHeader
    title="Alerts"
    description="What to be told about. Arrivals and departures are set per vehicle or person, under Known."
  >
    {#snippet actions()}
      <button type="button" class="btn" disabled={testing} onclick={test}>
        <Icon name="send" size={14} /> Send a test
      </button>
      <button type="button" class="btn btn-primary" onclick={() => (adding = true)}>
        <Icon name="plus" size={14} /> New alert
      </button>
    {/snippet}
  </PageHeader>

  {#if watches.error}<ErrorState message={watches.error} onretry={watches.load} />{/if}
  {#if !watches.data}
    {#if !watches.error}<Skeleton count={4} height="h-16" />{/if}
  {:else}
    <ul class="surface divide-y divide-line">
      {#each watches.data as w (w.uuid)}
        <li class="flex flex-wrap items-center gap-3 p-3">
          <Icon name={KIND[w.kind]} class={w.enabled ? 'text-accent-text' : 'text-fg-3'} />
          <div class="min-w-40 flex-1">
            <p class="text-body font-medium {w.enabled ? '' : 'text-fg-2'}">{w.name}</p>
            <p class="text-meta text-fg-2">
              {explain(w)}{w.last_fired_at ? `. Last ${ago(w.last_fired_at)}` : ''}
            </p>
          </div>
          <div class="ml-auto flex items-center gap-3">
            {#if w.scene_on}<span class="chip chip-accent">True now</span>{/if}
            <span class="chip {w.priority === 'urgent' ? 'chip-danger' : ''}">
              {PRIORITY[w.priority]}
            </span>
            <button
              type="button"
              role="switch"
              aria-checked={w.enabled}
              aria-label="{w.name} alerts"
              class="relative h-6 w-10 rounded-full border border-line-strong {w.enabled
                ? 'bg-accent-fill'
                : 'bg-surface-3'}"
              onclick={() => toggle(w)}
            >
              <span
                class="absolute top-0.5 size-4.5 rounded-full bg-white transition-[left] {w.enabled
                  ? 'left-4.5'
                  : 'left-0.5'}"
              ></span>
            </button>
            <button
              type="button"
              class="btn-sm btn-ghost btn-icon"
              aria-label="Edit {w.name}"
              onclick={() => (editing = w)}
            >
              <Icon name="pencil" size={14} />
            </button>
            <button
              type="button"
              class="btn-sm btn-ghost btn-icon"
              aria-label="Delete {w.name}"
              onclick={() => (removing = w)}
            >
              <Icon name="trash-2" size={14} />
            </button>
          </div>
        </li>
      {/each}
    </ul>
  {/if}

  <h2 class="mt-8 mb-3 text-title font-semibold">Sent</h2>
  {#if sent.data?.length}
    <ul class="surface divide-y divide-line">
      {#each sent.data as n (n.uuid)}
        <li class="flex flex-wrap items-center gap-3 p-3">
          <div class="min-w-48 flex-1">
            <p class="text-body font-medium">{n.title}</p>
            <p class="text-meta text-fg-2">{n.body}</p>
            {#if n.error}<p class="text-meta text-danger-text break-words">{n.error}</p>{/if}
          </div>
          <span class="chip {n.status === 'sent' ? 'chip-success' : n.error ? 'chip-danger' : ''}">
            {n.channel}
            {n.status === 'sent' ? 'sent' : n.status === 'failed' ? 'failed' : 'waiting'}
          </span>
          <time class="text-meta text-fg-2 tabular-nums" datetime={n.created_at}>
            {house.clock.when(n.created_at)}
          </time>
        </li>
      {/each}
    </ul>
  {:else if sent.data}
    <EmptyState icon="bell" title="Nothing sent yet" />
  {:else if sent.error}
    <ErrorState message={sent.error} onretry={sent.load} />
  {/if}
</PageShell>

{#if adding}
  <Modal title="New alert" side onclose={() => (adding = false)}>
    <WatchForm onsaved={saved} oncancel={() => (adding = false)} />
  </Modal>
{/if}
{#if editing}
  <Modal title="Edit {editing.name}" side onclose={() => (editing = undefined)}>
    <WatchForm watch={editing} onsaved={saved} oncancel={() => (editing = undefined)} />
  </Modal>
{/if}
{#if removing}
  {const w = $derived(removing)}
  <ConfirmDialog
    title="Delete the alert {w.name}?"
    message="You can also switch it off and keep it."
    onconfirm={() => remove(w)}
    oncancel={() => (removing = undefined)}
  />
{/if}
