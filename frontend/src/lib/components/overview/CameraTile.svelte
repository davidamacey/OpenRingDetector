<!--
  A camera's newest picture, dated, at most 480 px wide, with "Look now". While the camera is
  asked the old picture dims under a sweeping shimmer; the new one fades in with a shutter flash.
-->
<script lang="ts">
  import { untrack } from 'svelte';
  import { media } from '#lib/api/client.js';
  import { ago } from '#lib/format.js';
  import {
    lastMotion,
    requestedAt,
    type Overview,
    type OverviewCamera,
  } from '#lib/overviewData.js';
  import { asked, look, type Look } from '#lib/snapshot.js';
  import { house } from '#lib/stores/clock.svelte.js';
  import Icon from '../ui/Icon.svelte';

  let {
    camera,
    view,
    onlook,
  }: {
    camera: OverviewCamera;
    view: Overview;
    /** Asks the camera for a picture and reads the overview again; throws what went wrong. */
    onlook: () => Promise<void>;
  } = $props();

  const reading = $derived({
    pending: camera.snapshot_pending,
    error: camera.snapshot_error,
    requestedAt: requestedAt(camera),
  });
  let shot = $state<Look>({ phase: 'idle' });
  let now = $state(Date.now());
  $effect(() => {
    const r = reading;
    shot = look(
      untrack(() => shot),
      r,
      Date.now()
    );
  });
  // The seconds count up, and the shimmer stops at 30 s, between two readings of the camera.
  $effect(() => {
    if (shot.phase !== 'asking') return;
    const timer = setInterval(() => {
      now = Date.now();
      shot = look(shot, reading, now);
    }, 1000);
    return () => clearInterval(timer);
  });

  async function press() {
    shot = asked(Date.now());
    now = Date.now();
    try {
      await onlook();
    } catch (err) {
      shot = { phase: 'failed', error: (err as Error).message };
    }
  }

  const picture = $derived(camera.picture);
  const src = $derived(
    picture?.event
      ? media.poster(picture.event, 960)
      : picture
        ? media.snapshot(camera.uuid, picture.at)
        : undefined
  );
  const old = $derived(picture ? Date.now() - Date.parse(picture.at) > 86_400_000 : false);
  const busy = $derived(shot.phase === 'asking');
  const motion = $derived(lastMotion(view, camera));
  const said = $derived(
    shot.phase === 'asking'
      ? 'Taking a picture'
      : shot.phase === 'arrived' && picture
        ? `New picture, ${house.clock.time(picture.at)}`
        : shot.phase === 'failed'
          ? shot.error
          : ''
  );
</script>

<article class="surface w-full max-w-[30rem] overflow-hidden" aria-labelledby="cam-{camera.uuid}">
  <div class="relative aspect-video overflow-hidden bg-surface-2">
    {#if src}
      {#key src}
        <img
          {src}
          alt="{camera.name}, {house.clock.when(picture!.at)}"
          fetchpriority="high"
          class="size-full animate-[fade-in_200ms_ease-out] object-cover transition-opacity duration-200 {busy
            ? 'opacity-60'
            : ''}"
        />
      {/key}
      {#if picture?.event}
        <a
          href="/events/{picture.event}"
          class="absolute inset-0 focus-visible:-outline-offset-2"
          aria-label="Open the clip of this picture"
        ></a>
      {/if}
    {:else}
      <div
        class="grid size-full place-items-center p-6 text-center text-body text-fg-2 transition-opacity {busy
          ? 'opacity-60'
          : ''}"
      >
        <div class="grid justify-items-center gap-2">
          <Icon name="camera" size={24} class="text-fg-3" />
          No picture yet. Look now asks the camera for one.
        </div>
      </div>
    {/if}
    {#if busy}
      <div class="shimmer pointer-events-none absolute inset-0" aria-hidden="true"></div>
      <span
        class="absolute top-2 right-2 grid size-7 place-items-center rounded-full bg-scrim/60 text-on-scrim"
        aria-hidden="true"
      >
        <Icon name="loader-circle" size={16} class="animate-spin" />
      </span>
    {/if}
    {#if shot.phase === 'arrived'}
      {#key picture?.at}
        <div
          class="pointer-events-none absolute inset-0 animate-[shutter_150ms_ease-out_forwards] bg-on-scrim opacity-0"
          aria-hidden="true"
        ></div>
      {/key}
    {/if}
  </div>

  <div class="grid gap-2 p-3">
    <div class="flex flex-wrap items-center gap-2">
      <h2 id="cam-{camera.uuid}" class="mr-auto text-title font-semibold">{camera.name}</h2>
      {#each view.scenes as scene (scene)}
        <span class="chip chip-accent"><Icon name="snowflake" size={12} /> {scene}</span>
      {/each}
      {#if camera.battery !== null}
        <span class="chip {camera.battery < 20 ? 'chip-warn' : ''}">
          Battery {camera.battery}%
        </span>
      {/if}
    </div>

    <p class="min-h-5 text-meta text-fg-2 tabular-nums">
      {#if shot.phase === 'asking'}
        Taking a picture… usually 5 to 10 seconds
        <span class="text-fg-3">({Math.max(0, Math.round((now - shot.since) / 1000))} s)</span>
      {:else if shot.phase === 'slow'}
        Still waiting for the camera. It may be asleep to save battery.
      {:else if shot.phase === 'failed'}
        <span class="text-warn-text">{shot.error}</span>
      {:else if !picture}
        The camera has not sent a picture yet.
      {:else if picture.event}
        Last clip, {house.clock.when(picture.at)}
        {#if old}<span class="chip chip-warn ml-1">Old</span>{/if}
      {:else}
        Live picture {house.clock.when(picture.at)} ({ago(picture.at)})
        {#if old}<span class="chip chip-warn ml-1">Old</span>{/if}
      {/if}
    </p>

    <div class="flex flex-wrap items-center justify-between gap-2">
      <button
        type="button"
        class="btn {shot.phase === 'failed' || shot.phase === 'slow' ? '' : 'btn-primary'}"
        disabled={busy}
        aria-busy={busy}
        onclick={press}
      >
        {#if busy}
          <Icon name="loader-circle" size={14} class="animate-spin" /> Looking…
        {:else if shot.phase === 'failed' || shot.phase === 'slow'}
          <Icon name="refresh-cw" size={14} /> Try again
        {:else}
          <Icon name="camera" size={14} /> Look now
        {/if}
      </button>
      {#if motion}
        <span class="text-meta text-fg-3">Last motion {ago(motion)}</span>
      {/if}
    </div>
    <p class="sr-only" aria-live="polite">{said}</p>
  </div>
</article>
