<script lang="ts">
  import AboutDialog from '#lib/components/shell/AboutDialog.svelte';
  import CopyBlock from '#lib/components/CopyBlock.svelte';
  import DescribeOlder from '#lib/components/system/DescribeOlder.svelte';
  import DescriberSettings from '#lib/components/system/DescriberSettings.svelte';
  import ZoneSettings from '#lib/components/system/ZoneSettings.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import type { IconName } from '#lib/components/ui/iconRegistry.js';
  import PageHeader from '#lib/components/ui/PageHeader.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import PeopleSettings from '#lib/components/system/PeopleSettings.svelte';
  import RingSignIn from '#lib/components/RingSignIn.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { bytes } from '#lib/format.js';
  import { system } from '#lib/stores/house.svelte.js';
  import { session } from '#lib/stores/session.svelte.js';

  let about = $state(false);
  let ringTitle = $state<HTMLElement>();

  const connecting = $derived(system.data?.ring === 'connecting');
  $effect(() => {
    if (connecting) return system.poll(2);
  });

  async function signedIn() {
    await system.load();
    // The form is gone, and the focus with it.
    ringTitle?.focus();
  }

  const STATE: Record<string, { icon: IconName; color: string; label: string }> = {
    ok: { icon: 'circle-check', color: 'text-success', label: 'Done' },
    todo: { icon: 'circle-dashed', color: 'text-warn', label: 'To do' },
    off: { icon: 'minus', color: 'text-fg-3', label: 'Off' },
    error: { icon: 'circle-alert', color: 'text-danger', label: 'Problem' },
  };
  const valves = $derived(
    JSON.stringify(
      {
        base_url: 'http://ring-detector-api:8000',
        api_key: 'the READ_TOKEN from .env',
        timeout_s: 30,
      },
      null,
      2
    )
  );
</script>

<PageShell title="Setup">
  <PageHeader title="Setup" description="What works, and what is left to do.">
    {#snippet actions()}
      <a class="btn" href="/system/how"><Icon name="scan-search" size={14} /> How it works</a>
      <button type="button" class="btn" aria-haspopup="dialog" onclick={() => (about = true)}>
        <Icon name="info" size={14} /> About
      </button>
    {/snippet}
  </PageHeader>
  {#if system.error}
    <div class="mb-4"><ErrorState message={system.error} onretry={system.load} /></div>
  {/if}
  {#if !system.data}
    {#if !system.error}<Skeleton shape="rows" count={7} />{/if}
  {:else}
    {const s = $derived(system.data)}
    <div class="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <section class="surface divide-y divide-line self-start" aria-label="Checklist">
        {#each s.checks as check (check.key)}
          {const state = $derived(STATE[check.state])}
          <div class="flex gap-3 p-4">
            <span title={state.label} class={state.color}>
              <Icon name={state.icon} size={20} />
              <span class="sr-only">{state.label}</span>
            </span>
            <div class="min-w-0 flex-1">
              {#if check.key === 'ring'}
                <h2 bind:this={ringTitle} tabindex="-1" class="w-fit text-body font-semibold">
                  {check.title}
                </h2>
                <p class="text-body text-fg-2 break-words" role="status">{check.detail}</p>
              {:else}
                <h2 class="text-body font-semibold">{check.title}</h2>
                <p class="text-body text-fg-2 break-words">{check.detail}</p>
              {/if}
              {#if check.key === 'ring' && (s.ring === 'sign_in' || s.ring === 'sign_in_again')}
                <RingSignIn
                  again={s.ring === 'sign_in_again'}
                  command={check.help}
                  onsignedin={signedIn}
                />
              {:else if check.help}
                <pre
                  class="mt-2 rounded-control border border-line bg-surface-0 p-2 text-meta break-words whitespace-pre-wrap select-all">{check.help}</pre>
              {/if}
              {#if check.key === 'descriptions' && s.describer && s.undescribed}
                <DescribeOlder clips={s.undescribed} />
              {/if}
            </div>
          </div>
        {/each}
      </section>

      <div class="grid content-start gap-4">
        <DescriberSettings />
        {#if session.role === 'owner'}<PeopleSettings />{/if}
        <section class="surface p-4" aria-labelledby="storage">
          <h2 id="storage" class="mb-2 text-title font-semibold">Storage</h2>
          <progress
            class="progress"
            max={s.clip_limit_bytes}
            value={s.clip_bytes}
            aria-label="Space used by clips"
          ></progress>
          <p class="mt-2 text-body">
            {bytes(s.clip_bytes)} of clips, limit {bytes(s.clip_limit_bytes)}
          </p>
          <p class="text-meta text-fg-2">{bytes(s.disk_free_bytes)} free on the disk</p>
          <dl class="mt-3 grid grid-cols-[1fr_auto] gap-y-1 text-body">
            <dt class="text-fg-2">Routine clips</dt>
            <dd>{s.keep_routine_days} days</dd>
            <dt class="text-fg-2">Known visitors, wildlife, alerts</dt>
            <dd>{s.keep_important_days} days</dd>
            <dt class="text-fg-2">Clips you keep</dt>
            <dd>for good</dd>
          </dl>
          <p class="mt-2 text-meta text-fg-3">After that the record and its best picture stay.</p>
        </section>

        <section class="surface p-4" aria-labelledby="chat">
          <h2 id="chat" class="mb-1 text-title font-semibold">Ask in Open WebUI</h2>
          <p class="mb-3 text-body text-fg-2">
            Questions such as "was the housekeeper there this week?" or "any bears lately?", with
            links back to the clips.
          </p>
          <ol class="mb-3 list-decimal space-y-1 pl-5 text-body text-fg-2">
            <li>Set OPENWEBUI_NETWORK, API_TOKEN and READ_TOKEN in .env and add the overlay.</li>
            <li>In Open WebUI, add integrations/openwebui/ring_detector_tools.py as a tool.</li>
            <li>Give the tool these settings.</li>
          </ol>
          <CopyBlock label="Tool settings" text={valves} />
        </section>
      </div>
    </div>
    <div class="mt-4"><ZoneSettings /></div>
  {/if}
</PageShell>

{#if about}<AboutDialog onclose={() => (about = false)} />{/if}
