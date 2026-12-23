import { api, ApiError, unwrap } from '#lib/api/client.js';

/** Whether the app needs a token, and whether this browser has given it. */
class Session {
  state = $state<'checking' | 'in' | 'out' | 'unreachable'>('checking');
  required = $state(false);

  async check() {
    try {
      const s = await unwrap(api.GET('/api/session'));
      this.required = s.required;
      this.state = s.signed_in ? 'in' : 'out';
    } catch {
      this.state = 'unreachable';
    }
  }

  /** Nothing when signed in, otherwise what went wrong in the reader's words. */
  async signIn(token: string): Promise<string> {
    try {
      await unwrap(api.POST('/api/session', { body: { token } }));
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
