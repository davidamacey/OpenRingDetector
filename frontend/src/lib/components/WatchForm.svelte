<script lang="ts">
  import { api, unwrap, type Watch, type WatchEdit, type WatchHit } from '#lib/api/client.js';
  import EventCard from './EventCard.svelte';
  import Icon from './ui/Icon.svelte';
  import Segmented from './ui/Segmented.svelte';

  let { watch, onsaved, oncancel }: { watch?: Watch; onsaved: () => void; oncancel: () => void } =
    $props();

  const LABELS = [
    ['person', 'Person'],
    ['car', 'Car'],
    ['truck', 'Truck or van'],
    ['motorcycle', 'Motorcycle'],
    ['bicycle', 'Bicycle'],
    ['bear', 'Bear'],
    ['deer', 'Deer'],
    ['raccoon', 'Raccoon'],
    ['fox', 'Fox'],
    ['coyote', 'Coyote'],
    ['bobcat', 'Bobcat'],
    ['turkey', 'Turkey'],
    ['dog', 'Dog'],
    ['cat', 'Cat'],
  ];
  const id = $props.id();

  // The form starts from the alert it was opened with and keeps its own copy.
  // svelte-ignore state_referenced_locally
  let form = $state({
    name: watch?.name ?? '',
    kind: watch?.kind ?? 'object',
    label: watch?.label ?? 'person',
    prompt: watch?.prompt ?? '',
    contrast: (watch?.contrast ?? []).join('\n'),
    threshold: watch?.threshold ?? 0.5,
    priority: watch?.priority ?? 'default',
    channels: watch?.channels ?? ['ntfy', 'email'],
    cooldown_minutes: watch?.cooldown_minutes ?? 30,
    enabled: watch?.enabled ?? true,
  } as Omit<Required<WatchEdit>, 'contrast'> & { contrast: string });
  let mode = $state(form.kind === 'object' && form.prompt ? 'words' : form.kind);
  let hits = $state.raw<WatchHit[]>();
  let error = $state('');
  let busy = $state(false);

  const byWords = $derived(mode === 'words' || mode === 'scene');
  const passing = $derived(hits?.filter((h) => h.score >= form.threshold).length ?? 0);
  const contrast = $derived(
    form.contrast
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean)
  );

  async function run(work: () => Promise<void>) {
    busy = true;
    error = '';
    try {
      await work();
    } catch (err) {
      error = (err as Error).message;
    }
    busy = false;
  }

  const tryIt = () =>
    run(async () => {
      const kind = mode === 'scene' ? ('scene' as const) : ('object' as const);
      hits = await unwrap(
        api.POST('/api/watches/try', { body: { kind, prompt: form.prompt, contrast } })
      );
    });

  const save = () =>
    run(async () => {
      const kind = mode === 'words' ? ('object' as const) : (mode as WatchEdit['kind']);
      const body: WatchEdit = {
        ...form,
        kind,
        contrast,
        label: mode === 'object' ? form.label : '',
        prompt: byWords ? form.prompt : '',
      };
      if (watch) {
        const params = { path: { uuid: watch.uuid } };
        await unwrap(api.PUT('/api/watches/{uuid}', { params, body }));
      } else await unwrap(api.POST('/api/watches', { body }));
      onsaved();
    });
</script>

<form
  class="grid gap-4"
  onsubmit={(e) => {
    e.preventDefault();
    void save();
  }}
>
  {#if !watch}
    <Segmented
      label="Tell me about"
      showLabel
      options={[
        { value: 'object', label: 'A thing' },
        { value: 'words', label: 'Anything, in words' },
        { value: 'scene', label: 'How it looks' },
      ]}
      value={mode}
      onchange={(value) => {
        mode = value;
        hits = undefined;
      }}
    />
  {/if}
  <div>
    <label class="label" for="{id}-name">Name, as the alert will say it</label>
    <input id="{id}-name" class="input" required maxlength="80" bind:value={form.name} />
  </div>

  {#if mode === 'object'}
    <div>
      <label class="label" for="{id}-label">Thing</label>
      <select id="{id}-label" class="select" bind:value={form.label}>
        {#each LABELS as [value, label] (value)}<option {value}>{label}</option>{/each}
      </select>
    </div>
  {:else if byWords}
    <div>
      <label class="label" for="{id}-prompt">
        {mode === 'scene' ? 'The picture shows' : 'Somewhere in the picture is'}
      </label>
      <input
        id="{id}-prompt"
        class="input"
        required
        minlength="3"
        maxlength="200"
        placeholder={mode === 'scene'
          ? 'a photo of a yard covered in snow'
          : 'a photo of a delivery van'}
        bind:value={form.prompt}
      />
      <p class="mt-1 text-meta text-fg-2">
        {mode === 'scene'
          ? 'You are told when it begins, not for every clip.'
          : 'Works for things that are easy to see. It cannot judge actions, such as someone falling.'}
      </p>
    </div>
    <details>
      <summary class="cursor-pointer text-meta text-fg-2">
        What it usually looks like instead
      </summary>
      <textarea
        class="input mt-2"
        rows="3"
        aria-label="What it usually looks like instead, one per line"
        placeholder="a photo of a yard with no snow"
        bind:value={form.contrast}></textarea>
    </details>
    <div>
      <button type="button" class="btn" disabled={busy || form.prompt.length < 3} onclick={tryIt}>
        <Icon name="scan-search" size={14} /> Try on past clips
      </button>
    </div>
  {/if}

  {#if mode === 'object' || byWords}
    <div>
      <label class="label" for="{id}-threshold">
        How sure it has to be: {Math.round(form.threshold * 100)}%
      </label>
      <input
        id="{id}-threshold"
        class="range"
        type="range"
        min="0.05"
        max="0.95"
        step="0.05"
        style="--fill:{((form.threshold - 0.05) / 0.9) * 100}%"
        bind:value={form.threshold}
      />
    </div>
  {/if}
  {#if hits}
    <div>
      <p class="mb-2 text-body" role="status">
        {passing} of the {hits.length} best clips would have set it off.
      </p>
      <div class="grid grid-cols-2 gap-2">
        {#each hits as hit (hit.event.uuid)}
          <div class={hit.score >= form.threshold ? '' : 'opacity-50'}>
            <EventCard event={hit.event} withDay note="{Math.round(hit.score * 100)}%" />
          </div>
        {/each}
      </div>
    </div>
  {/if}

  <div class="grid gap-4 sm:grid-cols-2">
    <Segmented
      label="Priority"
      showLabel
      options={[
        { value: 'default', label: 'Normal' },
        { value: 'high', label: 'High' },
        { value: 'urgent', label: 'Urgent' },
      ]}
      value={form.priority ?? 'default'}
      onchange={(value) => (form.priority = value as WatchEdit['priority'])}
    />
    <div>
      <label class="label" for="{id}-cooldown">Then stay quiet for (minutes)</label>
      <input
        id="{id}-cooldown"
        class="input"
        type="number"
        min="0"
        max="10080"
        required
        bind:value={form.cooldown_minutes}
      />
    </div>
  </div>
  <fieldset class="flex gap-4">
    <legend class="label">Send by</legend>
    <label class="flex items-center gap-2 text-body">
      <input type="checkbox" value="ntfy" bind:group={form.channels} /> Phone (ntfy)
    </label>
    <label class="flex items-center gap-2 text-body">
      <input type="checkbox" value="email" bind:group={form.channels} /> Email
    </label>
  </fieldset>
  {#if error}<p class="text-meta text-danger-text" role="alert">{error}</p>{/if}
  <div class="flex justify-end gap-2">
    <button type="button" class="btn" onclick={oncancel}>Cancel</button>
    <button type="submit" class="btn btn-primary" disabled={busy}>Save</button>
  </div>
</form>
