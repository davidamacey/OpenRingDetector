/** A page of a list the server gives out newest first, with a cursor to the next one. */
export interface Page<T> {
  items: T[];
  next: string | null;
}

/** The API's largest page. */
const MAX = 100;

/**
 * A list read a page at a time. Only the answer to the newest question is kept: a slow answer
 * to an old filter, or an older page of a list that has since been reloaded, is dropped.
 */
export class Pager<T extends { uuid: string }> {
  items = $state.raw<T[]>();
  next = $state<string | null>(null);
  error = $state('');
  /** The first page is loading. */
  busy = $state(false);
  /** An older page is loading. */
  more = $state(false);
  #olderFailed = false;
  #turn = 0;
  #fetch: (cursor: string | undefined, limit: number) => Promise<Page<T>>;
  #size: number;

  constructor(
    fetch: (cursor: string | undefined, limit: number) => Promise<Page<T>>,
    size: number
  ) {
    this.#fetch = fetch;
    this.#size = size;
  }

  /** The first page, replacing whatever was there. */
  load = async () => {
    const mine = ++this.#turn;
    this.busy = true;
    this.more = false;
    try {
      const page = await this.#fetch(undefined, this.#size);
      if (mine !== this.#turn) return;
      this.items = page.items;
      this.next = page.next;
      this.error = '';
      this.#olderFailed = false;
    } catch (err) {
      if (mine === this.#turn) this.error = (err as Error).message;
    }
    if (mine === this.#turn) this.busy = false;
  };

  /** The next older page, added at the end. */
  loadMore = async () => {
    if (!this.next || this.more || this.busy) return;
    const mine = this.#turn;
    this.more = true;
    try {
      const page = await this.#fetch(this.next, this.#size);
      if (mine !== this.#turn) return;
      const have = (this.items ?? []).map((i) => i.uuid);
      this.items = [...(this.items ?? []), ...page.items.filter((i) => !have.includes(i.uuid))];
      this.next = page.next;
      this.error = '';
      this.#olderFailed = false;
    } catch (err) {
      if (mine !== this.#turn) return;
      this.error = (err as Error).message;
      this.#olderFailed = true;
    } finally {
      if (mine === this.#turn) this.more = false;
    }
  };

  /** Tries again what failed, keeping the older pages already shown. */
  retry = () => (this.#olderFailed ? this.loadMore() : this.load());

  /** Puts back a list kept earlier, and drops any answer still on its way. */
  restore(kept: Page<T>) {
    this.#turn++;
    this.busy = this.more = false;
    this.items = kept.items;
    this.next = kept.next;
  }

  /**
   * Reads again the part of the list already shown, so changes made elsewhere appear without
   * losing the older pages.
   */
  refresh = async () => {
    const old = this.items ?? [];
    const size = Math.min(Math.max(old.length, this.#size), MAX);
    const mine = ++this.#turn;
    try {
      const page = await this.#fetch(undefined, size);
      if (mine !== this.#turn) return;
      if (old.length <= size) {
        this.items = page.items;
        this.next = page.next;
      } else {
        const fresh = page.items.map((i) => i.uuid);
        this.items = [...page.items, ...old.slice(size).filter((i) => !fresh.includes(i.uuid))];
      }
    } catch {
      // What is shown stays; the next filter change or reload brings it up to date.
    }
  };

  /** Shows a changed item where it is. */
  replace(item: T) {
    this.items = this.items?.map((i) => (i.uuid === item.uuid ? item : i));
  }

  /** Takes an item out of the list. */
  remove(item: T) {
    this.items = this.items?.filter((i) => i.uuid !== item.uuid);
  }
}
