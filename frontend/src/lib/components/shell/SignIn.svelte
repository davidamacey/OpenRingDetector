<script lang="ts">
  import { session } from '#lib/stores/session.svelte.js';

  let token = $state('');
  let error = $state('');
  let busy = $state(false);

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    busy = true;
    try {
      error = (await session.signIn(token)) ? '' : 'That is not the token.';
    } catch {
      error = 'The server cannot be reached.';
    }
    busy = false;
  }
</script>

<main class="grid min-h-dvh place-items-center p-4">
  <form class="surface w-full max-w-sm p-6" onsubmit={submit}>
    <img src="/favicon.svg" alt="" class="mb-4 size-12 rounded-card" />
    <h1 class="text-h1 font-semibold">Ring Detector</h1>
    <p class="mb-4 text-body text-fg-2">Enter the API_TOKEN from the .env file of the server.</p>
    <label class="label" for="token">Token</label>
    <input
      id="token"
      class="input"
      type="password"
      autocomplete="current-password"
      required
      {@attach (node) => node.focus()}
      bind:value={token}
    />
    {#if error}<p class="mt-2 text-meta text-danger-text" role="alert">{error}</p>{/if}
    <button type="submit" class="btn btn-primary mt-4 w-full" disabled={busy}>Sign in</button>
  </form>
</main>
