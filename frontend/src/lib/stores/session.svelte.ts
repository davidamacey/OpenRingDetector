/** Whether the app needs a token, and whether this browser has given it. */
class Session {
  state = $state<'checking' | 'in' | 'out' | 'unreachable'>('checking');
  required = $state(false);

  async check() {
    try {
      const response = await fetch('/api/session');
      if (!response.ok) throw new Error();
      const s: { required: boolean; signed_in: boolean } = await response.json();
      this.required = s.required;
      this.state = s.signed_in ? 'in' : 'out';
    } catch {
      this.state = 'unreachable';
    }
  }

  async signIn(token: string): Promise<boolean> {
    const response = await fetch('/api/session', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token }),
    });
    if (response.ok) this.state = 'in';
    return response.ok;
  }

  async signOut() {
    await fetch('/api/session', { method: 'DELETE' });
    this.state = 'out';
  }

  expired() {
    this.state = 'out';
  }
}

export const session = new Session();
