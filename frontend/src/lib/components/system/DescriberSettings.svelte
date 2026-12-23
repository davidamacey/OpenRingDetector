<!-- The models that describe clips: which, in what order, and whether each one answers. -->
<script lang="ts">
  import { tick } from 'svelte';
  import { announce } from '#lib/announce.svelte.js';
  import { api, unwrap, type LlmProvider } from '#lib/api/client.js';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { duration } from '#lib/format.js';
  import { changed, lastTry, move, toEdit } from '#lib/providers.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { system } from '#lib/stores/house.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';

  const saved = new Resource(() => unwrap(api.GET('/api/llm-providers')));
  let draft = $state<LlmProvider[]>([]);
  let saving = $state(false);
  let testing = $state('');
  let tried = $state<Record<string, { ok: boolean; text: string }>>({});

  $effect(() => {
    void saved.load();
  });
  $effect(() => {
    if (saved.data && !dirty) draft = saved.data.providers.map((p) => ({ ...p }));
  });

  const dirty = $derived(saved.data && draft.length ? changed(draft, saved.data.providers) : false);
  const labels = $derived(Object.fromEntries(draft.map((p) => [p.name, p.label])));

  async function shift(index: number, by: -1 | 1) {
    const name = draft[index].name;
    draft = move(draft, index, by);
    const at = draft.findIndex((p) => p.name === name);
    announce(`${draft[at].label} is now number ${at + 1} of ${draft.length}`);
    await tick();
    // Keep the focus on the button that was pressed, or on the other one at either end.
    const pressed = document.getElementById(`move-${name}-${by}`) as HTMLButtonElement | null;
    (pressed?.disabled ? document.getElementById(`move-${name}-${-by}`) : pressed)?.focus();
  }

  async function save() {
    saving = true;
    try {
      const body = toEdit(draft);
      const after = await unwrap(api.PUT('/api/llm-providers', { body }));
      draft = after.providers.map((p) => ({ ...p }));
      await saved.load();
      void system.load();
      toast.success('Saved. The worker uses it within 15 seconds');
    } catch (err) {
      toast.error((err as Error).message);
    }
    saving = false;
  }

  async function test(p: LlmProvider) {
    testing = p.name;
    try {
      const result = await unwrap(
        api.POST('/api/llm-providers/{name}/test', { params: { path: { name: p.name } } })
      );
      const text = result.ok
        ? `Answered in ${duration(result.latency_ms)}: "${result.summary}"`
        : `${result.error} (after ${duration(result.latency_ms)})`;
      tried = { ...tried, [p.name]: { ok: result.ok, text } };
      await saved.load();
    } catch (err) {
      tried = { ...tried, [p.name]: { ok: false, text: (err as Error).message } };
    }
    testing = '';
  }
</script>

<section class="surface p-4" aria-labelledby="describers">
  <h2 id="describers" class="text-title font-semibold">Clip descriptions</h2>
  <p class="mt-1 mb-3 text-body text-fg-2">
    The models that write what happened in a clip and spot accidents, asked in this order. When one
    is off or does not answer, the next one gets the clip at once. Keys stay in .env.
  </p>

  {#if saved.error}
    <ErrorState message={saved.error} onretry={saved.load} />
  {:else if !saved.data}
    <Skeleton shape="rows" count={3} />
  {:else}
    <ol class="grid gap-3">
      {#each draft as p, i (p.name)}
        {const last = $derived(lastTry(p))}
        {const result = $derived(tried[p.name])}
        <li class="rounded-control border border-line bg-surface-0 p-3">
          <div class="flex flex-wrap items-center gap-2">
            <span class="text-meta text-fg-3 tabular-nums" aria-hidden="true">{i + 1}.</span>
            <h3 class="text-body font-semibold">{p.label}</h3>
            {#if !p.set_up}
              <span class="chip">Not set up</span>
            {:else if p.enabled}
              <span class="chip chip-success">On</span>
            {:else}
              <span class="chip">Off</span>
            {/if}
            <span class="ml-auto flex gap-1">
              <button
                type="button"
                id="move-{p.name}--1"
                class="btn-sm btn-icon"
                disabled={i === 0}
                aria-label="Move {p.label} up"
                onclick={() => shift(i, -1)}
              >
                <Icon name="arrow-up" size={14} />
              </button>
              <button
                type="button"
                id="move-{p.name}-1"
                class="btn-sm btn-icon"
                disabled={i === draft.length - 1}
                aria-label="Move {p.label} down"
                onclick={() => shift(i, 1)}
              >
                <Icon name="arrow-down" size={14} />
              </button>
            </span>
          </div>

          <label class="check mt-2">
            <input type="checkbox" bind:checked={p.enabled} /> Ask it
          </label>
          <div class="mt-2 grid gap-2 sm:grid-cols-2">
            <div>
              <label class="label" for="model-{p.name}">Model</label>
              <input
                id="model-{p.name}"
                class="input"
                maxlength="200"
                placeholder={p.default_model}
                bind:value={p.model}
              />
            </div>
            {#if p.name === 'local'}
              <div>
                <label class="label" for="url-{p.name}">Address</label>
                <input
                  id="url-{p.name}"
                  class="input"
                  type="url"
                  maxlength="500"
                  placeholder={p.default_url || 'http://host:8000/v1'}
                  bind:value={p.url}
                />
              </div>
            {/if}
          </div>

          <dl class="mt-2 grid gap-x-3 gap-y-1 text-meta sm:grid-cols-[auto_minmax(0,1fr)]">
            <dt class="text-fg-3">Key</dt>
            <dd class="text-fg-2">
              {#if p.key_set}
                Set in .env ({p.key_env})
              {:else if p.name === 'local'}
                None ({p.key_env} in .env, if the server wants one)
              {:else}
                Not set. Add {p.key_env} to .env and restart
              {/if}
            </dd>
            <dt class="text-fg-3">Sends</dt>
            <dd class="text-fg-2">{p.sends}</dd>
            <dt class="text-fg-3">Last time</dt>
            <dd class={last.tone === 'error' ? 'text-danger' : 'text-fg-2'}>{last.text}</dd>
          </dl>

          <div class="mt-2 flex flex-wrap items-center gap-2">
            <button
              type="button"
              class="btn-sm"
              disabled={!p.set_up || dirty || testing !== ''}
              onclick={() => test(p)}
            >
              <Icon name={testing === p.name ? 'loader-circle' : 'send'} size={14} />
              {testing === p.name ? 'Testing' : 'Test'}
            </button>
            <p class="min-w-0 flex-1 text-meta break-words" role="status">
              {#if result}
                <span class={result.ok ? 'text-success' : 'text-danger'}>{result.text}</span>
              {:else if dirty && p.set_up}
                <span class="text-fg-3">Save first to test the new settings</span>
              {/if}
            </p>
          </div>
        </li>
      {/each}
    </ol>

    <div class="mt-3 flex flex-wrap items-center gap-2">
      <button type="button" class="btn btn-primary" disabled={!dirty || saving} onclick={save}>
        <Icon name="check" size={14} /> Save
      </button>
      {#if dirty}
        <button
          type="button"
          class="btn"
          onclick={() => saved.data && (draft = saved.data.providers.map((p) => ({ ...p })))}
        >
          Undo changes
        </button>
      {/if}
      <p class="text-meta text-fg-3">A test sends a small made-up picture, never a camera's.</p>
    </div>

    <h3 class="mt-4 mb-1 text-body font-semibold">Newest descriptions</h3>
    {#if saved.data.recent.length}
      <ul class="grid gap-1 text-meta">
        {#each saved.data.recent as r (r.uuid)}
          <li class="flex flex-wrap gap-x-2">
            <a class="text-accent-text hover:underline" href="/events/{r.uuid}">
              {house.clock.day(r.occurred_at)}, {house.clock.time(r.occurred_at)}
            </a>
            <span class="text-fg-2">
              {r.provider ? labels[r.provider] : 'A model no longer set'} ({r.model})
            </span>
          </li>
        {/each}
      </ul>
    {:else}
      <p class="text-meta text-fg-3">None yet.</p>
    {/if}
  {/if}
</section>
