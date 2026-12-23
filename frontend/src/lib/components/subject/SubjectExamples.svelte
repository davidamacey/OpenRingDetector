<!-- The pictures it is recognised by, and those it is told apart from. -->
<script lang="ts">
  import { api, media, unwrap, type Example } from '#lib/api/client.js';
  import { toast } from '#lib/stores/toast.svelte.js';
  import Icon from '../ui/Icon.svelte';

  let { name, examples, onchange }: { name: string; examples: Example[]; onchange: () => void } =
    $props();

  async function forget(example: Example) {
    try {
      await unwrap(
        api.DELETE('/api/examples/{uuid}', { params: { path: { uuid: example.uuid } } })
      );
      onchange();
    } catch (err) {
      toast.error((err as Error).message);
    }
  }
</script>

<section aria-labelledby="examples">
  <h2 id="examples" class="text-title font-semibold">What {name} looks like</h2>
  <p class="text-meta text-fg-2">
    To add one, select it on a clip. Add one at night as well: the camera has no colour then.
  </p>
  {#each [true, false] as positive (positive)}
    {const group = $derived(examples.filter((e) => e.positive === positive))}
    {#if group.length}
      <h3 class="mt-3 mb-2 text-body font-medium">{positive ? 'This is it' : 'This is not'}</h3>
      <ul class="grid grid-cols-3 gap-2 sm:grid-cols-4 lg:grid-cols-6">
        {#each group as example (example.uuid)}
          <li class="relative">
            {#if example.has_crop}
              <img
                src={media.example(example.uuid)}
                alt=""
                loading="lazy"
                class="aspect-4/3 w-full rounded-control object-cover"
              />
            {:else}
              <div class="aspect-4/3 rounded-control bg-surface-2"></div>
            {/if}
            {#if example.automatic}
              <span
                class="absolute bottom-1 left-1 rounded-chip bg-scrim/70 px-1 text-caption text-on-scrim"
              >
                Added for you
              </span>
            {/if}
            <button
              type="button"
              class="btn-sm btn-icon absolute top-1 right-1"
              aria-label="Remove this example"
              onclick={() => forget(example)}
            >
              <Icon name="x" size={12} />
            </button>
          </li>
        {/each}
      </ul>
    {/if}
  {/each}
  {#if examples.some((e) => e.automatic)}
    <p class="mt-3 text-meta text-fg-2">
      Added for you: the other vehicles or people in a picture you taught from.
    </p>
  {/if}
</section>
