import { beforeEach, describe, expect, it, vi } from 'vitest';

const answer = vi.hoisted(() => ({ status: 200, body: {} as unknown }));
const reply = () =>
  Promise.resolve({
    data: answer.status < 300 ? answer.body : undefined,
    error: answer.status < 300 ? undefined : answer.body,
    response: new Response(null, { status: answer.status === 204 ? 204 : answer.status }),
  });

vi.mock('#lib/api/client.js', async (original) => ({
  ...(await original<typeof import('#lib/api/client.js')>()),
  api: { GET: reply, POST: reply, DELETE: reply },
}));

const { session } = await import('./session.svelte');

describe('the session', () => {
  beforeEach(() => {
    session.state = 'in';
  });

  it('stays signed in when the server could not sign it out', async () => {
    answer.status = 502;
    answer.body = undefined;
    expect(await session.signOut()).toBe('The server answered 502');
    expect(session.state).toBe('in');
  });

  it('signs out when the server forgot the session', async () => {
    answer.status = 204;
    answer.body = undefined;
    expect(await session.signOut()).toBe('');
    expect(session.state).toBe('out');
  });

  it('says the token is wrong only when the server says so', async () => {
    session.state = 'out';
    answer.status = 401;
    answer.body = { detail: 'That is not the token' };
    expect(await session.signIn('nope')).toBe('That is not the token.');
    answer.status = 503;
    answer.body = undefined;
    expect(await session.signIn('right')).toBe('The server answered 503');
    expect(session.state).toBe('out');
  });

  it('knows who signed in and what they may do', async () => {
    session.state = 'out';
    answer.status = 200;
    answer.body = { required: true, signed_in: true, role: 'viewer', name: 'Kim' };
    expect(await session.signIn('ord.x.y')).toBe('');
    expect([session.role, session.name]).toEqual(['viewer', 'Kim']);
    answer.status = 204;
    answer.body = undefined;
    await session.signOut();
    expect([session.role, session.name]).toEqual([null, '']);
  });
});
