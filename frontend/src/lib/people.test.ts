import { describe, expect, it } from 'vitest';
import { KINDS, blank, randomTopic, routeText, toEdit, toggled } from './people';

describe('people', () => {
  it('offers every alert kind once', () => {
    expect(new Set(KINDS.map((k) => k.kind)).size).toBe(KINDS.length);
    expect(KINDS.length).toBe(10);
    expect(KINDS.at(-1)).toEqual({ kind: 'stay', label: 'End-of-stay report' });
  });

  it('adds and takes away a kind, in the order shown', () => {
    expect(toggled(['payment'], 'arrival', true)).toEqual(['arrival', 'payment']);
    expect(toggled(['arrival', 'payment'], 'arrival', false)).toEqual(['payment']);
  });

  it('starts a new person as a viewer who is told nothing', () => {
    expect(blank()).toEqual({ name: '', role: 'viewer', kinds: [], ntfy_topic: '', email: '' });
  });

  it('sends only what can be edited', () => {
    const person = { uuid: 'u', ...blank(), name: 'Kim' };
    expect(toEdit(person)).toEqual({ ...blank(), name: 'Kim' });
  });

  it('makes a topic nobody can guess', () => {
    expect(randomTopic()).toMatch(/^ring-[0-9a-f]{32}$/);
    expect(randomTopic()).not.toBe(randomTopic());
  });

  it('says where their alerts go', () => {
    expect(routeText({ ...blank(), uuid: 'u' })).toBe('No alerts');
    const some = { ...blank(), uuid: 'u', kinds: ['object' as const], ntfy_topic: 'kim' };
    expect(routeText(some)).toBe('Animals and things: ntfy topic kim');
    expect(routeText({ ...some, email: 'kim@example.com' })).toBe(
      'Animals and things: ntfy topic kim and kim@example.com'
    );
    expect(routeText({ ...some, ntfy_topic: '' })).toBe('Chosen, but no topic or email to send to');
  });
});
