<!-- The areas of each camera's picture that are ignored, or where visits count. -->
<script lang="ts">
  import { api, unwrap } from '#lib/api/client.js';
  import CameraZones from '#lib/components/system/CameraZones.svelte';
  import ErrorState from '#lib/components/ui/ErrorState.svelte';
  import Skeleton from '#lib/components/ui/Skeleton.svelte';
  import { Resource } from '#lib/resource.svelte.js';

  const cameras = new Resource(() => unwrap(api.GET('/api/cameras')));
  $effect(() => {
    void cameras.load();
  });
</script>

<section class="surface p-4" aria-labelledby="zones">
  <h2 id="zones" class="text-title font-semibold">Areas on the picture</h2>
  <p class="mt-1 mb-3 max-w-prose text-body text-fg-2">
    Draw over the road to ignore it: whatever stands there is dropped before any alert. Draw where
    cars park, and only a vehicle standing there counts as a visit. Where a thing stands is the
    bottom middle of its box.
  </p>
  {#if cameras.error}
    <ErrorState message={cameras.error} onretry={cameras.load} />
  {:else if !cameras.data}
    <Skeleton shape="rows" count={3} />
  {:else}
    <div class="grid gap-6 lg:grid-cols-2">
      {#each cameras.data as camera (camera.uuid)}
        <CameraZones {camera} />
      {:else}
        <p class="text-body text-fg-2">No camera yet: sign in to Ring first.</p>
      {/each}
    </div>
  {/if}
</section>
