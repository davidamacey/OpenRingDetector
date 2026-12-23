<!-- The owner's Ring account: email and password, then the code Ring sends. -->
<script lang="ts">
  import { tick } from 'svelte';
  import { announce } from '#lib/announce.svelte.js';
  import { api, ApiError, unwrap } from '#lib/api/client.js';

  let { again, command, onsignedin }: { again: boolean; command: string; onsignedin: () => void } =
    $props();

  const id = $props.id();
  let email = $state('');
  let password = $state('');
  let code = $state('');
  let step = $state<'password' | 'code'>('password');
  let busy = $state(false);
  /** Ring refused what was typed; shown next to the field. */
  let refused = $state('');
  let error = $state('');
  let passwordField = $state<HTMLInputElement>();
  let codeField = $state<HTMLInputElement>();

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    if (busy) return;
    busy = true;
    refused = error = '';
    try {
      const { outcome } = await unwrap(
        api.POST('/api/ring/sign-in', { body: { email, password, code: code || null } })
      );
      if (outcome === 'signed_in') {
        password = code = '';
        announce('Signed in to Ring. Connecting to your cameras.');
        onsignedin();
      } else {
        step = 'code';
        announce('Ring sent you a code.');
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 400) refused = err.message;
      else error = (err as Error).message;
    }
    busy = false;
    if (!error) {
      await tick();
      const field = step === 'code' ? codeField : passwordField;
      field?.focus();
      if (refused) field?.select();
    }
  }

  async function startAgain() {
    password = code = refused = error = '';
    step = 'password';
    await tick();
    passwordField?.focus();
  }
</script>

{#snippet problem()}
  {#if refused}
    <p id="{id}-refused" class="mt-1 text-meta text-danger-text" role="alert">{refused}</p>
  {/if}
{/snippet}

<form class="mt-3 grid max-w-sm gap-3" onsubmit={submit}>
  {#if step === 'password'}
    {#if !window.isSecureContext}
      <p class="rounded-control border border-warn-line bg-warn-soft p-2 text-meta text-warn-text">
        This page is not on HTTPS, so others on your network could read the password. Use HTTPS, or
        the command below.
      </p>
    {/if}
    <div>
      <label class="label" for="{id}-email">Ring email</label>
      <input
        id="{id}-email"
        class="input"
        type="email"
        autocomplete="username"
        required
        maxlength="254"
        bind:value={email}
      />
    </div>
    <div>
      <label class="label" for="{id}-password">Ring password</label>
      <input
        id="{id}-password"
        class="input"
        type="password"
        autocomplete="current-password"
        required
        maxlength="200"
        aria-invalid={!!refused}
        aria-describedby={refused ? `${id}-refused` : `${id}-kept`}
        bind:this={passwordField}
        bind:value={password}
      />
      {@render problem()}
      <p id="{id}-kept" class="mt-1 text-meta text-fg-2">It goes to Ring and is not kept here.</p>
    </div>
  {:else}
    <div>
      <label class="label" for="{id}-code">Code Ring sent you</label>
      <input
        id="{id}-code"
        class="input"
        inputmode="numeric"
        autocomplete="one-time-code"
        required
        maxlength="12"
        aria-invalid={!!refused}
        aria-describedby={refused ? `${id}-refused` : `${id}-where`}
        bind:this={codeField}
        bind:value={code}
      />
      {@render problem()}
      <p id="{id}-where" class="mt-1 text-meta text-fg-2">
        Look in your text messages, your email or your authenticator app.
      </p>
    </div>
  {/if}
  {#if error}<p class="text-meta text-danger-text" role="alert">{error}</p>{/if}
  <div class="flex gap-2">
    <button type="submit" class="btn btn-primary" aria-disabled={busy}>
      {#if busy}
        Asking Ring…
      {:else if step === 'code'}
        Confirm code
      {:else}
        {again ? 'Sign in again' : 'Sign in to Ring'}
      {/if}
    </button>
    {#if step === 'code'}
      <button type="button" class="btn btn-ghost" disabled={busy} onclick={startAgain}>
        Start again
      </button>
    {/if}
  </div>
  <p class="text-meta text-fg-2">
    Or in a terminal: <code class="break-words select-all">{command}</code>
  </p>
</form>
