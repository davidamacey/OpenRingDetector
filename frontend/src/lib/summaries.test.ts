import { describe, expect, it } from 'vitest';
import { cloudSenders, describingHeld, olderLabel, pollSeconds, ranges } from './summaries';

describe('ranges', () => {
  it('asks once for the days that are loaded, whatever their order', () => {
    expect(ranges(['2026-01-31', '2026-01-02', '2026-01-15'])).toEqual([
      { from: '2026-01-02', to: '2026-01-31' },
    ]);
  });

  it('asks again where the days reach further than the server answers at once', () => {
    expect(ranges(['2026-06-01', '2026-03-01', '2026-01-01'])).toEqual([
      { from: '2026-06-01', to: '2026-06-01' },
      { from: '2026-01-01', to: '2026-03-01' },
    ]);
  });

  it('keeps 92 days in one request and no more', () => {
    expect(ranges(['2026-04-02', '2026-01-01'])).toHaveLength(1);
    expect(ranges(['2026-04-03', '2026-01-01'])).toHaveLength(2);
  });

  it('asks nothing for no days', () => {
    expect(ranges([])).toEqual([]);
  });
});

describe('a clip waiting for its description', () => {
  const described = { status: 'done', describe_status: 'pending' } as const;

  it('says so and looks less often while the model does not answer', () => {
    expect(describingHeld(described, 'waiting')).toBe(true);
    expect(pollSeconds(described, 'waiting')).toBe(30);
    expect(describingHeld(described, 'ok')).toBe(false);
    expect(pollSeconds(described, 'ok')).toBe(4);
  });

  it('keeps looking often while the clip itself is on its way', () => {
    expect(pollSeconds({ status: 'pending', describe_status: 'none' }, 'waiting')).toBe(4);
  });

  it('does not look again when nothing is to come', () => {
    expect(pollSeconds({ status: 'done', describe_status: 'done' }, 'waiting')).toBe(0);
    expect(pollSeconds(undefined, 'ok')).toBe(0);
  });
});

describe('describing older clips', () => {
  const provider = (name: 'local' | 'claude' | 'openai', enabled = true, set_up = true) => ({
    name,
    enabled,
    set_up,
  });

  it('names the companies the pictures may go to', () => {
    expect(cloudSenders([provider('local'), provider('claude'), provider('openai')])).toEqual([
      'Anthropic',
      'OpenAI',
    ]);
  });

  it('names nobody for a local model or one that is off or has no key', () => {
    expect(
      cloudSenders([provider('local'), provider('claude', false), provider('openai', true, false)])
    ).toEqual([]);
  });

  it('counts the clips in the button', () => {
    expect(olderLabel(1)).toBe('Describe 1 older clip');
    expect(olderLabel(37)).toBe('Describe 37 older clips');
  });
});
