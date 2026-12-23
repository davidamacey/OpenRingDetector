import { api, unwrap } from '#lib/api/client.js';
import { Resource } from '#lib/resource.svelte.js';

/** The state of the system, shared by the header, the System page and every time on screen. */
export const system = new Resource(() => unwrap(api.GET('/api/system')));
