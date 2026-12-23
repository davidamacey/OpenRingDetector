<script lang="ts">
  import { afterNavigate, goto } from '$app/navigation';
  import { page } from '$app/state';
  import { api, media, unwrap } from '#lib/api/client.js';
  import DetectionPanel from '#lib/components/DetectionPanel.svelte';
  import DrawBoxPanel from '#lib/components/DrawBoxPanel.svelte';
  import ClipProcessing from '#lib/components/how/ClipProcessing.svelte';
  import KnownMatch from '#lib/components/KnownMatch.svelte';
  import Thumb from '#lib/components/Thumb.svelte';
  import EmptyState from '#lib/components/ui/EmptyState.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Icon from '#lib/components/ui/Icon.svelte';
  import PageShell from '#lib/components/ui/PageShell.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { accident, badge, headline } from '#lib/events.js';
  import { things } from '#lib/format.js';
  import {
    backTo,
    boxLabel,
    panelFor,
    recognised,
    toName,
    unnamedLabels,
    writtenBy,
  } from '#lib/known.js';
  import { Resource } from '#lib/resource.svelte.js';
  import { centre } from '#lib/scroll.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import { system } from '#lib/stores/house.svelte.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import { describingHeld, pollSeconds } from '#lib/summaries.js';
  import { partOf } from '#lib/visit.js';

  const uuid = $derived(page.params.uuid ?? '');
  const event = $derived.by(() => {
    const path = { uuid };
    return new Resource(() => unwrap(api.GET('/api/events/{uuid}', { params: { path } })));
  });
  const e = $derived(event.data);
  const every = $derived(pollSeconds(e, system.data?.describer_state));
  $effect(() => {
    if (every) return event.poll(every);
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
      (best, f, i) =>
        f.available && (!frames[best].available || interest(i) > interest(best)) ? i : best,
      0
    );
  });
  const at = $derived(frameAt ?? start);
  const frame = $derived(e?.frames[at]);
  const detection = $derived(frame?.detections.find((d) => d.uuid === selected));
  // Small boxes go on top, or a large one would cover them.
  const boxes = $derived([...(frame?.detections ?? [])].sort((a, b) => b.w * b.h - a.w * a.h));
  // Who the clip recognised is told first; only the cars and people nobody named are asked about.
  const subjects = new Resource(() => unwrap(api.GET('/api/subjects')));
  $effect(() => {
    void subjects.load();
  });
  const subjectOf = (uuid: string | null) => subjects.data?.find((s) => s.uuid === uuid);
  const known = $derived(recognised(e?.frames ?? []));
  const nameable = $derived(unnamedLabels(frame?.detections ?? []));
  const anyNameable = $derived(e?.frames.some((f) => toName(f.detections).length));
  const stored = $derived((e?.frames ?? []).flatMap((f, i) => (f.available ? [i] : [])));
  const place = $derived(stored.indexOf(at));
  // Doorbells record square or tall pictures, cameras wide ones.
  let ratio = $state(16 / 9);
  let playing = $state(false);
  $effect(() => {
    void uuid;
    frameAt = selected = undefined;
    playing = false;
  });

  const kind = $derived(e && badge(e));
  function step(by: number) {
    const to = stored[place + by];
    if (to !== undefined) show(to);
  }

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
    else if (ev.key === '[' && e?.previous) void goto(`/events/${e.previous}`);
    else if (ev.key === ']' && e?.next) void goto(`/events/${e.next}`);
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

  // Back to the page it was opened from, with its filters and its place.
  let from = $state<string>();
  afterNavigate((nav) => (from = nav.from ? nav.from.url.pathname + nav.from.url.search : from));
  const names = $derived(Object.fromEntries((subjects.data ?? []).map((s) => [s.uuid, s.name])));
  const backLink = $derived(backTo(from, names));
  function back(ev: MouseEvent) {
    if (!from || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
    ev.preventDefault();
    history.back();
  }

  let strip = $state<HTMLUListElement>();
  $effect(() => centre(strip?.children[place] as HTMLElement | undefined));
</script>

<svelte:window {onkeydown} />

{#snippet keeping()}
  {#if e}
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
  {/if}
{/snippet}

<PageShell title={e ? headline(e) : 'Event'} wide>
  <a
    href={backLink.href}
    class="mb-1 inline-flex min-h-8 items-center gap-1 text-body text-fg-2 hover:text-fg-1 max-md:min-h-11 pointer-coarse:min-h-11 md:mb-2"
    onclick={back}
  >
    <Icon name="arrow-left" size={14} />
    {backLink.label}
  </a>
  {#if event.missing}
    <EmptyState
      icon="video-off"
      title="This clip is not here"
      description="It may have been deleted, or the link may be wrong."
    >
      {#snippet action()}<a class="btn btn-primary" href="/timeline">Open the timeline</a>{/snippet}
    </EmptyState>
  {:else if event.error}
    <div class="mb-4"><ErrorState message={event.error} onretry={event.load} /></div>
  {/if}
  {#if !e || !kind}
    {#if !event.error}<Skeleton shape="split" />{/if}
  {:else}
    <header class="mb-4 flex flex-wrap items-center gap-x-3 gap-y-2">
      <div class="min-w-full flex-1 sm:min-w-0">
        <h1 class="text-h1 font-semibold">{headline(e)}</h1>
        <p class="text-body text-fg-2">
          {house.clock.when(e.occurred_at)}, {e.camera}
        </p>
        {#each e.visits as visit (visit.uuid)}
          <a
            href="/visits/{visit.uuid}"
            class="mt-1 flex min-h-8 w-fit items-center gap-1 text-body text-accent-text hover:underline pointer-coarse:min-h-11"
          >
            {partOf(visit, house.clock)}
            <Icon name="chevron-right" size={14} />
          </a>
        {/each}
      </div>
      <div class="flex gap-1" role="group" aria-label="Clips of the same day">
        <a
          class="btn btn-icon"
          href={e.previous ? `/events/${e.previous}` : undefined}
          aria-disabled={!e.previous}
          aria-label="Previous clip of the day"
          title="Previous clip of the day ([ key)"
        >
          <Icon name="chevron-left" />
        </a>
        <a
          class="btn btn-icon"
          href={e.next ? `/events/${e.next}` : undefined}
          aria-disabled={!e.next}
          aria-label="Next clip of the day"
          title="Next clip of the day (] key)"
        >
          <Icon name="chevron-right" />
        </a>
      </div>
      <span class="chip {kind.chip}"><Icon name={kind.icon} size={12} /> {kind.label}</span>
      <div class="flex gap-2 max-md:hidden">{@render keeping()}</div>
    </header>

    <div class="split-grid">
      <div class="min-w-0">
        <div class="surface overflow-hidden bg-scrim">
          {#if playing && e.has_clip}
            <!-- Starts because the viewer pressed Play. -->
            <!-- svelte-ignore a11y_media_has_caption, a11y_autoplay -->
            <video
              src={media.clip(e.uuid)}
              controls
              autoplay
              playsinline
              poster={frame?.available ? media.frame(frame.uuid, 1280) : undefined}
              style="aspect-ratio:{ratio}"
              class="max-h-[75dvh] w-full"
            ></video>
          {:else if frame?.available}
            <div
              class="relative mx-auto"
              style="aspect-ratio:{ratio};max-width:calc(75dvh * {ratio})"
            >
              <img
                src={media.frame(frame.uuid, 1280)}
                srcset="{media.frame(frame.uuid, 800)} 800w, {media.frame(
                  frame.uuid,
                  1280
                )} 1280w, {media.frame(frame.uuid)} 1920w"
                sizes="(width < 64rem) 100vw, calc(100vw - 38rem)"
                alt="{e.camera} camera, {Math.round(frame.t_s)} seconds in"
                fetchpriority="high"
                class="size-full"
                onload={(ev) => {
                  const img = ev.currentTarget as HTMLImageElement;
                  ratio = img.naturalWidth / img.naturalHeight;
                }}
              />
              <ul aria-label="Boxes in this picture">
                {#each boxes as d (d.uuid)}
                  <li>
                    <button
                      type="button"
                      aria-label={boxLabel(d)}
                      aria-pressed={selected === d.uuid}
                      class="group absolute cursor-pointer rounded-chip border-2 ring-1 ring-scrim/50 before:absolute before:-inset-1 pointer-coarse:before:-inset-2 {selected ===
                      d.uuid
                        ? 'z-20 border-accent bg-accent-soft'
                        : d.subject
                          ? 'border-success hover:bg-success-soft'
                          : 'border-on-scrim/80 hover:border-accent hover:bg-accent-soft'}"
                      style="left:{d.x * 100}%;top:{d.y * 100}%;width:{d.w * 100}%;height:{d.h *
                        100}%"
                      onclick={() => (selected = selected === d.uuid ? undefined : d.uuid)}
                    >
                      <span
                        aria-hidden="true"
                        class="pointer-events-none absolute left-0 z-10 rounded-chip bg-scrim/75 px-1 text-caption whitespace-nowrap text-on-scrim {d.y >
                        0.06
                          ? 'bottom-full mb-0.5'
                          : 'top-0'} {d.subject || selected === d.uuid
                          ? ''
                          : 'max-sm:hidden group-focus-visible:block'}"
                      >
                        {d.subject ?? d.label}
                      </span>
                    </button>
                  </li>
                {/each}
              </ul>
            </div>
          {:else}
            <div
              class="grid aspect-video place-content-center bg-surface-1 justify-items-center gap-3 p-6 text-center text-body text-fg-2"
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

        {#if e.has_clip || stored.length}
          <div class="mt-3 flex flex-wrap items-center gap-2">
            {#if e.has_clip}
              <button type="button" class="btn btn-primary" onclick={() => (playing = !playing)}>
                <Icon name={playing ? 'images' : 'play'} size={14} />
                {playing ? 'Pictures' : 'Play clip'}
              </button>
            {/if}
            {#if stored.length > 1 && !playing}
              <button
                type="button"
                class="btn btn-icon"
                aria-label="Previous picture"
                title="Previous picture (left key)"
                disabled={place <= 0}
                onclick={() => step(-1)}
              >
                <Icon name="chevron-left" />
              </button>
              <button
                type="button"
                class="btn btn-icon"
                aria-label="Next picture"
                title="Next picture (right key)"
                disabled={place === stored.length - 1}
                onclick={() => step(1)}
              >
                <Icon name="chevron-right" />
              </button>
              <p class="text-meta text-fg-2 tabular-nums">{place + 1} of {stored.length}</p>
            {/if}
            {#if boxes.length && !playing}
              <p class="text-meta text-fg-2 max-sm:w-full sm:ml-auto">
                {anyNameable
                  ? 'Select a box to name it or find it in other clips.'
                  : 'Select a box to see it closer or find it in other clips.'}
              </p>
            {/if}
          </div>
          {#if stored.length > 1}
            <ul
              bind:this={strip}
              class="relative mt-3 flex gap-2 overflow-x-auto pb-2"
              aria-label="Pictures"
            >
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
                        class="absolute right-1 bottom-1 rounded-chip bg-scrim/70 px-1 text-caption text-on-scrim tabular-nums"
                      >
                        {Math.round(f.t_s)} s
                      </span>
                    </button>
                  </li>
                {/if}
              {/each}
            </ul>
          {/if}
        {/if}
        <!-- On a phone, under the picture and in thumb reach. -->
        <div class="mt-3 flex gap-2 md:hidden">{@render keeping()}</div>
      </div>

      <aside class="grid content-start gap-4 sm:max-lg:grid-cols-2">
        {#if detection && !playing}
          <!-- Under the picture on a small screen, so bring it up; the margin clears the bottom bar. -->
          <div
            class="scroll-mb-24 sm:max-lg:col-span-2"
            {@attach (node) => node.scrollIntoView({ block: 'nearest' })}
          >
            {#if panelFor(detection) === 'known'}
              <KnownMatch
                {detection}
                subject={subjectOf(detection.subject_uuid)}
                onclose={() => (selected = undefined)}
                onchange={() => void event.load()}
              />
            {:else}
              <DetectionPanel
                {detection}
                onclose={() => (selected = undefined)}
                onchange={() => void event.load()}
              />
            {/if}
          </div>
        {/if}

        {#if !detection && !playing}
          {#each known as d (d.uuid)}
            <div class="sm:max-lg:col-span-2">
              <KnownMatch
                detection={d}
                subject={subjectOf(d.subject_uuid)}
                onchange={() => void event.load()}
              />
            </div>
          {/each}
        {/if}

        {#if !detection && !playing && anyNameable}
          <section class="surface p-4 sm:max-lg:col-span-2" aria-labelledby="who">
            <h2 id="who" class="mb-1 text-title font-semibold">Who is this?</h2>
            <p class="mb-3 text-meta text-fg-2">
              Select a car or person to say it is one of the known, or to name someone new. A
              vehicle named here is watched for from the next clip on.
            </p>
            {#if nameable.length}
              <ul class="flex flex-wrap gap-2">
                {#each nameable as n (n.detection.uuid)}
                  <li>
                    <button
                      type="button"
                      class="flex w-28 flex-col overflow-hidden rounded-control border border-line-strong bg-surface-2 text-left hover:border-accent"
                      onclick={() => (selected = n.detection.uuid)}
                    >
                      <Thumb
                        src={media.crop(n.detection.uuid)}
                        icon={n.detection.teachable === 'person' ? 'user' : 'car'}
                        whole
                        class="h-16 w-full"
                      />
                      <span class="px-2 py-1 text-meta">{n.label}</span>
                    </button>
                  </li>
                {/each}
              </ul>
            {:else}
              <p class="text-meta text-fg-2">No car or person in this picture; try another one.</p>
            {/if}
          </section>
        {/if}

        {#if !detection && !playing && frame?.available}
          {#key frame.uuid}
            <div class="sm:max-lg:col-span-2">
              <DrawBoxPanel event={e.uuid} {frame} onchange={() => void event.load()} />
            </div>
          {/key}
        {/if}

        <section class="surface p-4" aria-labelledby="what">
          <h2 id="what" class="mb-2 text-title font-semibold">What happened</h2>
          {#if e.incident && e.incident !== 'none'}
            <p class="chip chip-danger mb-2">
              <Icon name="triangle-alert" size={12} />
              {accident(e.incident)}
            </p>
          {/if}
          {#if e.summary}
            <p class="text-body">{e.summary}</p>
            <p class="mt-1 text-meta text-fg-3">Written by {writtenBy(e.described_by)}</p>
          {:else if e.describe_status === 'pending'}
            <p class="text-body text-fg-2">
              {describingHeld(e, system.data?.describer_state)
                ? 'Waiting for the model.'
                : 'Being described now.'}
            </p>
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
            <dd>{things(e.labels) || 'Nothing recognised'}</dd>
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
                  No longer stored
                {:else if e.starred}
                  Kept for good
                {:else}
                  Kept {e.important
                    ? system.data.keep_important_days
                    : system.data.keep_routine_days} days
                {/if}
              </dd>
            {/if}
          </dl>
        </section>

        <div class="sm:max-lg:col-span-2"><ClipProcessing processing={e.processing} /></div>
      </aside>
    </div>
  {/if}
</PageShell>
