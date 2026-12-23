import { describe, expect, it } from 'vitest';
import { Pager, type Page } from './pager.svelte';

interface Item {
  uuid: string;
  note?: string;
}

const items = (...ids: string[]): Item[] => ids.map((uuid) => ({ uuid }));

/** A server whose answers the test hands out when it wants, in any order. */
function server() {
  const asked: {
    cursor?: string;
    limit: number;
    answer: (p: Page<Item>) => void;
    fail: (m: string) => void;
  }[] = [];
  const fetch = (cursor: string | undefined, limit: number) =>
    new Promise<Page<Item>>((resolve, reject) =>
      asked.push({ cursor, limit, answer: resolve, fail: (m) => reject(new Error(m)) })
    );
  return { asked, fetch };
}

const settle = () => new Promise((r) => setTimeout(r));

describe('a paged list', () => {
  it('adds an older page once, however often it is asked for', async () => {
    const s = server();
    const list = new Pager(s.fetch, 2);
    const first = list.load();
    s.asked[0].answer({ items: items('a', 'b'), next: 'c1' });
    await first;
    void list.loadMore();
    void list.loadMore();
    expect(s.asked).toHaveLength(2);
    s.asked[1].answer({ items: items('c', 'd'), next: null });
    await settle();
    expect(list.items?.map((i) => i.uuid)).toEqual(['a', 'b', 'c', 'd']);
  });

  it('keeps the answer to the newest question when an older one arrives late', async () => {
    const s = server();
    const list = new Pager(s.fetch, 2);
    void list.load();
    void list.load();
    s.asked[1].answer({ items: items('new'), next: null });
    await settle();
    s.asked[0].answer({ items: items('old'), next: null });
    await settle();
    expect(list.items?.map((i) => i.uuid)).toEqual(['new']);
    expect(list.busy).toBe(false);
  });

  it('does not ask for an older page while the first one is loading', async () => {
    const s = server();
    const list = new Pager(s.fetch, 2);
    const first = list.load();
    s.asked[0].answer({ items: items('a'), next: 'c1' });
    await first;
    void list.load();
    void list.loadMore();
    expect(s.asked).toHaveLength(2);
  });

  it('drops the failure of an older page that belongs to a list since reloaded', async () => {
    const s = server();
    const list = new Pager(s.fetch, 2);
    const first = list.load();
    s.asked[0].answer({ items: items('a'), next: 'c1' });
    await first;
    void list.loadMore();
    const second = list.load();
    s.asked[2].answer({ items: items('x'), next: null });
    await second;
    s.asked[1].fail('gone');
    await settle();
    expect(list.error).toBe('');
    expect(list.items?.map((i) => i.uuid)).toEqual(['x']);
  });

  it('retries only the older page that failed, keeping the ones shown', async () => {
    const s = server();
    const list = new Pager(s.fetch, 2);
    const first = list.load();
    s.asked[0].answer({ items: items('a', 'b'), next: 'c1' });
    await first;
    const older = list.loadMore();
    s.asked[1].fail('The server cannot be reached');
    await older;
    expect(list.error).toBe('The server cannot be reached');
    void list.retry();
    expect(s.asked[2].cursor).toBe('c1');
    s.asked[2].answer({ items: items('c'), next: null });
    await settle();
    expect(list.items?.map((i) => i.uuid)).toEqual(['a', 'b', 'c']);
    expect(list.error).toBe('');
  });

  it('reads the shown part again without losing the older pages', async () => {
    const s = server();
    const list = new Pager(s.fetch, 2);
    list.restore({ items: items('a', 'b', 'c', 'd'), next: 'e1' });
    const again = list.refresh();
    expect(s.asked[0]).toMatchObject({ cursor: undefined, limit: 4 });
    s.asked[0].answer({
      items: [{ uuid: 'a', note: 'starred' }, ...items('b', 'c', 'd')],
      next: 'e1',
    });
    await again;
    expect(list.items?.[0].note).toBe('starred');
    expect(list.items).toHaveLength(4);
    expect(list.next).toBe('e1');
  });

  it('changes one item in place', () => {
    const list = new Pager(server().fetch, 2);
    list.restore({ items: items('a', 'b', 'c'), next: null });
    list.replace({ uuid: 'b', note: 'paid' });
    list.remove({ uuid: 'c' });
    expect(list.items).toEqual([{ uuid: 'a' }, { uuid: 'b', note: 'paid' }]);
  });
});
