import { describe, expect, it } from 'vitest';
import { asked, look, SLOW_MS, type Look } from './snapshot';

const idle: Look = { phase: 'idle' };
const camera = (over: Partial<Parameters<typeof look>[1]> = {}) => ({
  pending: false,
  error: null,
  requestedAt: null,
  ...over,
});

describe('Look now', () => {
  it('rests until asked', () => {
    expect(look(idle, camera(), 1000)).toEqual(idle);
  });

  it('is asking from the moment the button is pressed', () => {
    expect(asked(5000)).toEqual({ phase: 'asking', since: 5000 });
  });

  it('keeps counting from when it was asked while the camera has not answered', () => {
    expect(look(asked(5000), camera({ pending: true }), 9000)).toEqual({
      phase: 'asking',
      since: 5000,
    });
  });

  it('counts from the time the server says it asked, when there is one', () => {
    const at = '2026-12-22T10:00:00.000Z';
    expect(look(idle, camera({ pending: true, requestedAt: at }), Date.parse(at) + 2000)).toEqual({
      phase: 'asking',
      since: Date.parse(at),
    });
  });

  it('picks up a picture another reader asked for', () => {
    expect(look(idle, camera({ pending: true }), 7000)).toEqual({ phase: 'asking', since: 7000 });
  });

  it('turns slow after 30 seconds', () => {
    expect(look(asked(0), camera({ pending: true }), SLOW_MS)).toMatchObject({ phase: 'asking' });
    expect(look(asked(0), camera({ pending: true }), SLOW_MS + 1)).toMatchObject({
      phase: 'slow',
    });
  });

  it('has arrived when the camera answers', () => {
    expect(look(asked(0), camera(), 4000)).toEqual({ phase: 'arrived' });
    expect(look({ phase: 'slow', since: 0 }, camera(), 40_000)).toEqual({ phase: 'arrived' });
  });

  it('has failed when the camera answers with an error', () => {
    expect(look(asked(0), camera({ error: 'The camera did not answer.' }), 4000)).toEqual({
      phase: 'failed',
      error: 'The camera did not answer.',
    });
  });

  it('shows an earlier failure when the page opens', () => {
    expect(look(idle, camera({ error: 'Asleep' }), 0)).toEqual({
      phase: 'failed',
      error: 'Asleep',
    });
  });

  it('stays arrived until asked again', () => {
    expect(look({ phase: 'arrived' }, camera(), 99_000)).toEqual({ phase: 'arrived' });
  });
});
