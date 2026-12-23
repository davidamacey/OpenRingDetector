import { api, ApiError, unwrap, type SessionInfo } from '#lib/api/client.js';

/** Whether the app needs a token, and whether this browser has given it. */
class Session {
  state = $state<'checking' | 'in' | 'out' | 'unreachable'>('checking');
  required = $state(false);
  /** An owner may change things, a viewer only look. Null while signed out. */
  role = $state<SessionInfo['role']>(null);
  /** Of a person added on Setup, else empty. */
  name = $state('');

  #take(s?: SessionInfo) {
    this.role = s?.role ?? null;
    this.name = s?.name ?? '';
  }

  async check() {
    try {
      const s = await unwrap(api.GET('/api/session'));
      this.required = s.required;
      this.#take(s);
      this.state = s.signed_in ? 'in' : 'out';
    } catch {
      this.state = 'unreachable';
    }
  }

  /** Nothing when signed in, otherwise what went wrong in the reader's words. */
  async signIn(token: string): Promise<string> {
    try {
      this.#take(await unwrap(api.POST('/api/session', { body: { token } })));
      this.state = 'in';
      return '';
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) return 'That is not the token.';
      return (err as Error).message;
    }
  }

  /** Signs out once the server has forgotten the session; the error otherwise. */
  async signOut(): Promise<string> {
    try {
      await unwrap(api.DELETE('/api/session'));
      this.#take();
      this.state = 'out';
      return '';
    } catch (err) {
      return (err as Error).message;
    }
  }

  expired() {
    this.state = 'out';
  }
}

export const session = new Session();
