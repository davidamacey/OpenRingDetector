<script lang="ts">
  import { api, unwrap, type Subject, type Watch } from '#lib/api/client.js';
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
  const subjects = new Resource(() => unwrap(api.GET('/api/subjects')));
  $effect(() => {
    void watches.load();
    void subjects.load();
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
    return `${what.charAt(0).toUpperCase()}${what.slice(1)}, at least ${Math.round(w.threshold * 100)}% sure`;
  }

  function comings(subject: Subject): string {
    const told = [subject.notify_arrival && 'arrives', subject.notify_departure && 'leaves'];
    const when = told.filter(Boolean).join(' and ');
    const pay = subject.pay_on_departure ? ', with a reminder to pay' : '';
    return when ? `You are told when it ${when}${pay}` : `No message${pay}`;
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
    removing = editing = undefined;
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
    description="What to be told about on any new clip: a bear, snow, an accident, the doorbell. Arrivals and departures of the vehicles and people you named are set under Known."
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

  {#if watches.error}
    <div class="mb-4"><ErrorState message={watches.error} onretry={watches.load} /></div>
  {/if}
  {#if !watches.data}
    {#if !watches.error}<Skeleton shape="rows" count={6} />{/if}
  {:else if !watches.data.length}
    <EmptyState
      icon="bell"
      title="No alerts yet"
      description="Be told when something you name shows up in a clip: a bear, a delivery van, snow."
    />
  {:else}
    <ul class="surface divide-y divide-line">
      {#each watches.data as w (w.uuid)}
        <li class="flex items-center gap-1 p-3 md:gap-2">
          <Icon
            name={KIND[w.kind]}
            size={18}
            class="mr-2 self-start md:self-center {w.enabled ? 'text-accent-text' : 'text-fg-3'}"
          />
          <div class="min-w-0 flex-1">
            <p
              class="flex flex-wrap items-center gap-x-2 gap-y-1 text-body font-medium {w.enabled
                ? ''
                : 'text-fg-2'}"
            >
              {w.name}
              {#if w.priority !== 'default'}
                <span class="chip {w.priority === 'urgent' ? 'chip-danger' : 'chip-warn'}">
                  {PRIORITY[w.priority]}
                </span>
              {/if}
              {#if w.scene_on}<span class="chip chip-accent">True now</span>{/if}
            </p>
            <p class="text-meta text-fg-2">{explain(w)}</p>
            {#if w.last_fired_at}
              <p class="text-meta text-fg-3">Last set off {ago(w.last_fired_at)}</p>
            {/if}
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={w.enabled}
            aria-label="{w.name} alerts"
            class="grid size-11 shrink-0 cursor-pointer place-items-center rounded-control"
            onclick={() => toggle(w)}
          >
            <span
              class="relative h-6 w-10 rounded-full border border-line-strong transition-colors {w.enabled
                ? 'bg-accent-fill'
                : 'bg-surface-3'}"
            >
              <span
                class="absolute top-0.5 size-4.5 rounded-full bg-white transition-[left] {w.enabled
                  ? 'left-4.5'
                  : 'left-0.5'}"
              ></span>
            </span>
          </button>
          <button
            type="button"
            class="btn-sm btn-ghost btn-icon shrink-0"
            aria-label="Edit {w.name}"
            title="Edit"
            onclick={() => (editing = w)}
          >
            <Icon name="pencil" size={14} />
          </button>
        </li>
      {/each}
    </ul>
  {/if}

  {#if subjects.data?.length}
    <section class="mt-8" aria-labelledby="comings">
      <h2 id="comings" class="text-title font-semibold">Arrivals and departures</h2>
      <p class="mb-3 text-meta text-fg-2">Set for each vehicle or person under Known.</p>
      <ul class="surface divide-y divide-line">
        {#each subjects.data as subject (subject.uuid)}
          <li>
            <a href="/known" class="flex items-center gap-3 p-3 hover:bg-surface-2">
              <Icon
                name={subject.kind === 'vehicle' ? 'car' : 'user'}
                size={18}
                class="mr-2 {subject.notify_arrival || subject.notify_departure
                  ? 'text-accent-text'
                  : 'text-fg-3'}"
              />
              <span class="min-w-0 flex-1">
                <span class="block text-body font-medium">{subject.name}</span>
                <span class="block text-meta text-fg-2">{comings(subject)}</span>
              </span>
              <Icon name="chevron-right" size={14} class="text-fg-3" />
            </a>
          </li>
        {/each}
      </ul>
    </section>
  {/if}

  <h2 class="mt-8 text-title font-semibold">Sent</h2>
  <p class="mb-3 text-meta text-fg-2">
    Every message to your phone or email. Only new clips send one; imported old clips never do.
  </p>
  {#if sent.data?.length}
    <ul class="surface divide-y divide-line">
      {#each sent.data as n (n.uuid)}
        <li class="flex items-start gap-3 p-3 md:items-center">
          <div class="min-w-0 flex-1">
            <p class="text-body font-medium">{n.title}</p>
            <p class="text-meta text-fg-2">{n.body}</p>
            {#if n.person}<p class="text-meta text-fg-3">For {n.person}</p>{/if}
            {#if n.error}<p class="text-meta text-danger-text break-words">{n.error}</p>{/if}
          </div>
          <div
            class="flex shrink-0 flex-col items-end gap-1 md:flex-row-reverse md:items-center md:gap-3"
          >
            <time class="text-meta text-fg-2 tabular-nums" datetime={n.created_at}>
              {house.clock.when(n.created_at)}
            </time>
            <span
              class="chip {n.status === 'sent' ? 'chip-success' : n.error ? 'chip-danger' : ''}"
            >
              {n.channel}
              {n.status === 'sent' ? 'sent' : n.status === 'failed' ? 'failed' : 'waiting'}
            </span>
          </div>
        </li>
      {/each}
    </ul>
  {:else if sent.data}
    <EmptyState
      icon="send"
      title="Nothing sent yet"
      description="Send a test to see one arrive on your phone."
    />
  {:else if sent.error}
    <ErrorState message={sent.error} onretry={sent.load} />
  {:else}
    <Skeleton shape="rows" />
  {/if}
</PageShell>

{#if adding}
  <Modal title="New alert" side onclose={() => (adding = false)}>
    <WatchForm onsaved={saved} oncancel={() => (adding = false)} />
  </Modal>
{/if}
{#if editing}
  <Modal title="Edit {editing.name}" side onclose={() => (editing = undefined)}>
    {const w = $derived(editing)}
    <WatchForm
      watch={w}
      onsaved={saved}
      oncancel={() => (editing = undefined)}
      ondelete={() => (removing = w)}
    />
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
