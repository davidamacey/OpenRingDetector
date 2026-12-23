<script lang="ts">
  import { page } from '$app/state';
  import { api, media, unwrap } from '#lib/api/client.js';
  import DetectionPanel from '#lib/components/DetectionPanel.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { badge, headline } from '#lib/events.js';
  import { things } from '#lib/format.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { system } from '#lib/stores/house.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';

  const uuid = $derived(page.params.uuid ?? '');
  const event = $derived.by(() => {
    const path = { uuid };
    return new Resource(() => unwrap(api.GET('/api/events/{uuid}', { params: { path } })));
  });
  const e = $derived(event.data);
  const waiting = $derived(e?.status === 'pending' || e?.describe_status === 'pending');
  $effect(() => {
    if (waiting) return event.poll(4);
    void event.load();
  });

  let frameAt = $state<number>();
  let selected = $state<string>();
  // Start on the picture that shows most; the clip is one press away.
  const start = $derived.by(() => {
    const frames = e?.frames ?? [];
    const interest = (i: number) =>
      frames[i].detections.reduce((n, d) => n + 1 + (d.subject ? 10 : 0) + d.w * d.h, 0);
    return frames.reduce(
      (best, f, i) => (f.available && interest(i) > interest(best) ? i : best),
      0
    );
  });
  const at = $derived(frameAt ?? start);
  const frame = $derived(e?.frames[at]);
  const detection = $derived(frame?.detections.find((d) => d.uuid === selected));
  let playing = $state(false);
  $effect(() => {
    void uuid;
    frameAt = selected = undefined;
    playing = false;
  });

  const kind = $derived(e && badge(e));
  const step = (by: number) => show(Math.min(Math.max(at + by, 0), (e?.frames.length ?? 1) - 1));

  function show(i: number) {
    playing = false;
    frameAt = i;
    selected = undefined;
  }

  function onkeydown(ev: KeyboardEvent) {
    const target = ev.target as HTMLElement;
    if (target.closest('input, textarea, select, video, dialog') || ev.ctrlKey || ev.metaKey)
      return;
    if (ev.key === 'ArrowLeft') step(-1);
    else if (ev.key === 'ArrowRight') step(1);
    else if (ev.key === 'Escape') selected = undefined;
  }

  async function act(call: Promise<unknown>, done: string) {
    try {
      await call;
      toast.success(done);
      await event.load();
    } catch (err) {
      toast.error((err as Error).message);
    }
  }
  const params = $derived({ path: { uuid } });
</script>

<svelte:window {onkeydown} />

<PageShell title={e ? headline(e) : 'Event'} wide>
  <a
    href="/timeline"
    class="mb-3 inline-flex items-center gap-1 text-body text-fg-2 hover:text-fg-1"
  >
    <Icon name="arrow-left" size={14} /> Timeline
  </a>
  {#if event.error}<ErrorState message={event.error} onretry={event.load} />{/if}
  {#if !e || !kind}
    {#if !event.error}<Skeleton count={2} height="h-96" />{/if}
  {:else}
    <header class="mb-4 flex flex-wrap items-center gap-x-3 gap-y-2">
      <div class="min-w-full flex-1 sm:min-w-0">
        <h1 class="text-h1 font-semibold">{headline(e)}</h1>
        <p class="text-body text-fg-2">
          {house.clock.when(e.occurred_at)}, {e.camera}
        </p>
      </div>
      <span class="chip {kind.chip}"><Icon name={kind.icon} size={12} /> {kind.label}</span>
      <button
        type="button"
        class="btn"
        aria-pressed={e.starred}
        title="A starred clip is never deleted"
        onclick={() =>
          act(
            unwrap(api.PATCH('/api/events/{uuid}', { params, body: { starred: !e.starred } })),
            e.starred ? 'No longer kept for good' : 'Kept for good'
          )}
      >
        <Icon name="star" size={14} />
        {e.starred ? 'Kept' : 'Keep'}
      </button>
      {#if e.has_clip}
        <a class="btn" href={media.clip(e.uuid)} download="ring-{e.occurred_at.slice(0, 19)}.mp4">
          <Icon name="download" size={14} /> Download
        </a>
      {/if}
    </header>

    <div class="grid gap-4 lg:grid-cols-[minmax(0,1fr)_22rem]">
      <div class="min-w-0">
        <div class="surface relative overflow-hidden">
          {#if playing && e.has_clip}
            <!-- Starts because the viewer pressed Play. -->
            <!-- svelte-ignore a11y_media_has_caption, a11y_autoplay -->
            <video
              src={media.clip(e.uuid)}
              controls
              autoplay
              playsinline
              class="aspect-video w-full bg-black"
            ></video>
          {:else if frame?.available}
            <div class="relative">
              <img
                src={media.frame(frame.uuid)}
                alt="The camera at {Math.round(frame.t_s)} seconds"
                class="aspect-video w-full object-fill"
              />
              {#each frame.detections as d (d.uuid)}
                <button
                  type="button"
                  aria-label="{d.subject ?? d.label}, select"
                  aria-pressed={selected === d.uuid}
                  class="absolute rounded-chip border-2 {selected === d.uuid
                    ? 'border-accent bg-accent-soft'
                    : d.subject
                      ? 'border-success hover:bg-success-soft'
                      : 'border-white/60 hover:border-accent hover:bg-accent-soft'}"
                  style="left:{d.x * 100}%;top:{d.y * 100}%;width:{d.w * 100}%;height:{d.h * 100}%"
                  onclick={() => (selected = selected === d.uuid ? undefined : d.uuid)}
                >
                  <span
                    class="absolute top-0 left-0 rounded-br-chip bg-black/70 px-1 text-caption whitespace-nowrap"
                  >
                    {d.subject ?? d.label}
                  </span>
                </button>
              {/each}
            </div>
          {:else}
            <div
              class="grid aspect-video place-content-center justify-items-center gap-3 p-6 text-center text-body text-fg-2"
            >
              {e.status === 'pending'
                ? 'Ring is still preparing the clip.'
                : (e.error ?? 'This picture is no longer stored.')}
              {#if e.status === 'failed'}
                <button
                  type="button"
                  class="btn"
                  onclick={() =>
                    act(
                      unwrap(api.POST('/api/events/{uuid}/retry', { params })),
                      'Trying the clip again'
                    )}
                >
                  <Icon name="refresh-cw" size={14} /> Try again
                </button>
              {/if}
            </div>
          {/if}
        </div>

        {#if e.frames.length}
          <div class="mt-3 flex items-center gap-2">
            {#if e.has_clip}
              <button type="button" class="btn btn-primary" onclick={() => (playing = !playing)}>
                <Icon name={playing ? 'images' : 'play'} size={14} />
                {playing ? 'Pictures' : 'Play clip'}
              </button>
            {/if}
            <p class="text-meta text-fg-2">
              Select a box to name it or find it in other clips. The left and right keys change the
              picture.
            </p>
          </div>
          <ul class="mt-3 flex gap-2 overflow-x-auto pb-2" aria-label="Pictures">
            {#each e.frames as f, i (f.uuid)}
              {#if f.available}
                <li class="shrink-0">
                  <button
                    type="button"
                    aria-label="Picture at {Math.round(f.t_s)} seconds"
                    aria-current={!playing && i === at}
                    class="relative block overflow-hidden rounded-control border-2 {!playing &&
                    i === at
                      ? 'border-accent'
                      : 'border-transparent hover:border-line-strong'}"
                    onclick={() => show(i)}
                  >
                    <img
                      src={media.frame(f.uuid, 240)}
                      alt=""
                      loading="lazy"
                      class="aspect-video w-32 object-cover"
                    />
                    <span
                      class="absolute right-1 bottom-1 rounded-chip bg-black/70 px-1 text-caption tabular-nums"
                    >
                      {Math.round(f.t_s)} s
                    </span>
                  </button>
                </li>
              {/if}
            {/each}
          </ul>
        {/if}
      </div>

      <aside class="grid content-start gap-4">
        {#if detection && !playing}
          <DetectionPanel
            {detection}
            onclose={() => (selected = undefined)}
            onchange={() => void event.load()}
          />
        {/if}

        <section class="surface p-4" aria-labelledby="what">
          <h2 id="what" class="mb-2 text-title font-semibold">What happened</h2>
          {#if e.incident && e.incident !== 'none'}
            <p class="chip chip-danger mb-2">
              <Icon name="triangle-alert" size={12} />
              {e.incident === 'likely'
                ? 'Likely accident or damage'
                : 'Possible accident or damage'}
            </p>
          {/if}
          {#if e.summary}
            <p class="text-body">{e.summary}</p>
            <p class="mt-1 text-meta text-fg-3">Written by {e.described_by ?? 'Ring'}</p>
          {:else if e.describe_status === 'pending'}
            <p class="text-body text-fg-2">Being described now.</p>
          {:else if e.describe_status === 'failed'}
            <p class="text-body text-warn-text">The vision model did not answer.</p>
          {:else}
            <p class="text-body text-fg-2">
              {things(e.labels) || 'Nothing was recognised.'}
            </p>
          {/if}
          {#if system.data?.describer && e.frames.length && e.describe_status !== 'pending'}
            <button
              type="button"
              class="btn-sm mt-3"
              onclick={() =>
                act(
                  unwrap(api.POST('/api/events/{uuid}/describe', { params })),
                  'Asked for a description'
                )}
            >
              <Icon name="sparkles" size={14} />
              {e.summary ? 'Describe again' : 'Describe'}
            </button>
          {/if}
        </section>

        <section class="surface p-4" aria-labelledby="facts">
          <h2 id="facts" class="mb-2 text-title font-semibold">Details</h2>
          <dl class="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-body">
            <dt class="text-fg-2">Seen</dt>
            <dd>{things(e.labels) || 'nothing'}</dd>
            {#if e.duration_s}
              <dt class="text-fg-2">Length</dt>
              <dd>{Math.round(e.duration_s)} s</dd>
            {/if}
            {#if e.alerts.length}
              <dt class="text-fg-2">Alerts</dt>
              <dd>{e.alerts.join(', ')}</dd>
            {/if}
            <dt class="text-fg-2">Trigger</dt>
            <dd>{e.kind === 'ding' ? 'Doorbell' : 'Motion'}</dd>
            {#if system.data}
              <dt class="text-fg-2">Clip</dt>
              <dd>
                {#if !e.has_clip}
                  not stored
                {:else if e.starred}
                  kept for good
                {:else}
                  kept {e.important
                    ? system.data.keep_important_days
                    : system.data.keep_routine_days} days
                {/if}
              </dd>
            {/if}
          </dl>
        </section>
      </aside>
    </div>
  {/if}
</PageShell>
