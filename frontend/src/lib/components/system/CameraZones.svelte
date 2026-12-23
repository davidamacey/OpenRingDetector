<!-- One camera's ignore and parking areas, drawn on its newest picture. -->
<script lang="ts">
  import { api, media, unwrap, type CameraOut, type ZoneEdit } from '#lib/api/client.js';
  import DrawSurface from '#lib/components/DrawSurface.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import Segmented from '#lib/components/ui/Segmented.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import type { Point } from '#lib/drawing.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';

  /** As the server allows. */
  const MAX_ZONES = 12;
  const KINDS = { ignore: 'Ignore', parking: 'Parking' };

  let { camera }: { camera: CameraOut } = $props();

  const params = $derived({ path: { uuid: camera.uuid } });
  const saved = new Resource(() => unwrap(api.GET('/api/cameras/{uuid}/zones', { params })));
  $effect(() => {
    void saved.load();
  });
  const stored = $derived<ZoneEdit[]>(
    // The client widens the pairs to arrays.
    (saved.data?.zones ?? []).map(({ kind, points }) => ({ kind, points: points as Point[] }))
  );
  // Undefined until something is drawn or removed, so a reload never overwrites the drawing.
  let draft = $state.raw<ZoneEdit[]>();
  const zones = $derived(draft ?? stored);
  const dirty = $derived(!!draft && JSON.stringify(draft) !== JSON.stringify(stored));
  let kind = $state<ZoneEdit['kind']>('ignore');
  let saving = $state(false);

  const picture = $derived(saved.data?.picture);
  const src = $derived(
    picture?.event
      ? media.poster(picture.event, 1280)
      : picture
        ? media.snapshot(camera.uuid, picture.at)
        : undefined
  );
  const shapes = $derived(
    zones.map((z, i) => ({ points: z.points, tone: z.kind, label: `${i + 1}` }))
  );

  function add(points: Point[]) {
    if (zones.length >= MAX_ZONES) {
      toast.error(`A camera can have ${MAX_ZONES} areas`);
      return;
    }
    draft = [...zones, { kind, points }];
  }

  async function save() {
    saving = true;
    try {
      await unwrap(api.PUT('/api/cameras/{uuid}/zones', { params, body: { zones } }));
      await saved.load();
      draft = undefined;
      toast.success('Saved. Clips from now on follow these areas');
    } catch (err) {
      toast.error((err as Error).message);
    }
    saving = false;
  }
</script>

<div class="grid gap-3">
  <h3 class="text-body font-semibold">{camera.name}</h3>
  {#if saved.error}
    <ErrorState message={saved.error} onretry={saved.load} />
  {:else if !saved.data}
    <Skeleton shape="rows" count={3} />
  {:else if !src}
    <p class="text-body text-fg-2">
      There is no picture of this camera yet. Press <a class="text-accent-text underline" href="/">
        Look now on the Overview
      </a> to take one.
    </p>
  {:else}
    <Segmented
      label="Draw an area to"
      showLabel
      options={[
        { value: 'ignore', label: 'Ignore' },
        { value: 'parking', label: 'Park in' },
      ]}
      value={kind}
      onchange={(v) => (kind = v as ZoneEdit['kind'])}
    />
    <DrawSurface
      mode="polygon"
      {src}
      alt="{camera.name}, {house.clock.when(picture!.at)}"
      label="Draw {kind === 'ignore' ? 'an area to ignore' : 'a parking area'} on {camera.name}"
      {shapes}
      ondone={add}
    />
    {#if zones.length}
      <ul class="grid gap-1" aria-label="Areas of {camera.name}">
        {#each zones as zone, i (i)}
          <li class="flex items-center gap-2 text-body">
            <span class="chip {zone.kind === 'ignore' ? 'chip-danger' : 'chip-success'}">
              {i + 1}. {KINDS[zone.kind]}
            </span>
            <span class="text-meta text-fg-2">{zone.points.length} corners</span>
            <button
              type="button"
              class="btn-sm btn-ghost ml-auto"
              aria-label="Remove area {i + 1}, {KINDS[zone.kind]}"
              onclick={() => (draft = zones.filter((_, at) => at !== i))}
            >
              <Icon name="trash-2" size={14} /> Remove
            </button>
          </li>
        {/each}
      </ul>
    {:else}
      <p class="text-meta text-fg-3">No areas drawn: the whole picture counts.</p>
    {/if}
    <div class="flex flex-wrap items-center gap-2">
      <button type="button" class="btn btn-primary" disabled={!dirty || saving} onclick={save}>
        <Icon name="check" size={14} /> Save areas
      </button>
      {#if dirty}
        <button type="button" class="btn" onclick={() => (draft = undefined)}>Undo changes</button>
      {/if}
    </div>
  {/if}
</div>
