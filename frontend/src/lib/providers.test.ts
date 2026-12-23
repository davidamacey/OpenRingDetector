import { describe, expect, it } from 'vitest';
import type { LlmProvider } from './api/client';
import { changed, lastTry, move, toEdit } from './providers';

const provider = (over: Partial<LlmProvider>) =>
  ({
    name: 'local',
    label: 'Local model',
    enabled: true,
    set_up: true,
    key_set: false,
    key_env: 'VLM_API_KEY',
    model: 'glimmer',
    default_model: 'glimmer',
    url: 'http://glimmer:8000/v1',
    default_url: 'http://glimmer:8000/v1',
    sends: '',
    last_ok_at: null,
    last_latency_ms: null,
    last_error: null,
    last_error_at: null,
    ...over,
  }) as LlmProvider;

const three = [
  provider({}),
  provider({
    name: 'claude',
    model: 'claude-haiku-5-5',
    default_model: 'claude-haiku-5-5',
    url: null,
  }),
  provider({ name: 'openai', model: 'gpt-6-luna', default_model: 'gpt-6-luna', url: null }),
];

describe('the order of the models', () => {
  it('moves one up or down', () => {
    expect(move(three, 2, -1).map((p) => p.name)).toEqual(['local', 'openai', 'claude']);
    expect(move(three, 0, 1).map((p) => p.name)).toEqual(['claude', 'local', 'openai']);
  });

  it('does nothing past either end, and leaves the list it was given', () => {
    expect(move(three, 0, -1)).toEqual(three);
    expect(move(three, 2, 1)).toEqual(three);
    move(three, 1, 1);
    expect(three.map((p) => p.name)).toEqual(['local', 'claude', 'openai']);
  });
});

describe('what is saved', () => {
  it('sends all three in order, and a model or address like .env as empty', () => {
    const edited = move(three, 1, -1);
    edited[1] = { ...edited[1], model: 'qwen-vl', enabled: false };
    expect(toEdit(edited)).toEqual({
      providers: [
        { name: 'claude', enabled: true, model: '', url: '' },
        { name: 'local', enabled: false, model: 'qwen-vl', url: '' },
        { name: 'openai', enabled: true, model: '', url: '' },
      ],
    });
  });

  it('knows when nothing changed', () => {
    expect(
      changed(
        three,
        three.map((p) => ({ ...p }))
      )
    ).toBe(false);
    expect(changed(move(three, 0, 1), three)).toBe(true);
    expect(changed([{ ...three[0], model: ' glimmer ' }, three[1], three[2]], three)).toBe(false);
    expect(changed([{ ...three[0], url: 'http://other/v1' }, three[1], three[2]], three)).toBe(
      true
    );
  });
});

describe('the last try', () => {
  const now = new Date('2026-12-22T12:00:00Z');

  it('says nothing was asked yet', () => {
    expect(lastTry(provider({}), now)).toEqual({ tone: 'none', text: 'Not asked yet' });
  });

  it('tells the newer of the last success and the last failure', () => {
    const both = provider({
      last_ok_at: '2026-12-22T11:55:00Z',
      last_latency_ms: 850,
      last_error: 'Nothing answers at that address',
      last_error_at: '2026-12-22T09:00:00Z',
    });
    expect(lastTry(both, now)).toEqual({ tone: 'ok', text: 'Worked 5 min ago, in 850 ms' });
    const failedLater = { ...both, last_error_at: '2026-12-22T11:58:00Z' };
    expect(lastTry(failedLater, now)).toEqual({
      tone: 'error',
      text: 'Failed 2 min ago: Nothing answers at that address',
    });
  });
});
