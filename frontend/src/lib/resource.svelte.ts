/** Data from the server for one view: load, reload, and refresh while the page is visible. */
export class Resource<T> {
  data = $state.raw<T>();
  error = $state('');
  #fetch: () => Promise<T>;
  #turn = 0;

  constructor(fetch: () => Promise<T>) {
    this.#fetch = fetch;
  }

  load = async () => {
    const turn = ++this.#turn;
    try {
      const data = await this.#fetch();
      // A slow answer to an old question must not replace a newer one.
      if (turn === this.#turn) {
        this.data = data;
        this.error = '';
      }
    } catch (err) {
      if (turn === this.#turn) this.error = (err as Error).message;
    }
  };

  /** Loads now and every `seconds`; the return value stops it. For use in `$effect`. */
  poll(seconds: number): () => void {
    void this.load();
    const refresh = () => {
      if (!document.hidden) void this.load();
    };
    const timer = setInterval(refresh, seconds * 1000);
    document.addEventListener('visibilitychange', refresh);
    return () => {
      clearInterval(timer);
      document.removeEventListener('visibilitychange', refresh);
    };
  }
}
