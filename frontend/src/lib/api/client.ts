import createClient, { type Middleware } from 'openapi-fetch';
import type { components, paths } from './types';
import { session } from '#lib/stores/session.svelte.js';

type S = components['schemas'];
export type Category = S['EventOut']['category'];
export type CabinEvent = S['EventOut'];
export type Detection = S['DetectionOut'];
export type Similar = S['SimilarOut'];
export type ReviewItem = S['ReviewItem'];
export type Subject = S['SubjectOut'];
export type SubjectDetail = S['SubjectDetail'];
export type SubjectEdit = S['SubjectEdit'];
export type Example = S['ExampleOut'];
export type Visit = S['VisitOut'];
export type StayReport = S['StayReportOut'];
export type Summary = S['SummaryOut'];
export type EventDetail = S['EventDetail'];
export type Watch = S['WatchOut'];
export type WatchEdit = S['WatchEdit'];
export type WatchHit = S['WatchTryHit'];
export type Stage = S['StageOut'];
export type Processing = S['ProcessingOut'];
export type LlmProvider = S['LlmProviderOut'];
export type LlmProvidersEdit = S['LlmProvidersEdit'];
export type SessionInfo = S['SessionOut'];
export type Person = S['UserOut'];
export type PersonEdit = S['UserEdit'];
export type AlertKind = Person['kinds'][number];
export type CameraOut = S['CameraOut'];
export type Frame = S['FrameOut'];
export type ZoneEdit = S['ZoneEdit'];
export type BoxTeach = S['BoxTeachIn'];

const signedOut: Middleware = {
  onResponse({ response, schemaPath }) {
    if (response.status === 401 && schemaPath !== '/api/session') session.expired();
  },
};

export const api = createClient<paths>();
api.use(signedOut);

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number
  ) {
    super(message);
  }
}

/** The data, or an Error with the server's own words. */
export async function unwrap<T>(call: Promise<{ data?: T; error?: unknown; response: Response }>) {
  let result;
  try {
    result = await call;
  } catch {
    throw new Error('The server cannot be reached');
  }
  if (result.response.ok) return result.data as T;
  throw new ApiError(
    detail(result.error) ?? `The server answered ${result.response.status}`,
    result.response.status
  );
}

function detail(error: unknown): string | undefined {
  const d = (error as { detail?: unknown } | undefined)?.detail;
  if (typeof d === 'string') return d;
  if (Array.isArray(d)) return d.map((e: { msg?: string }) => e.msg).join('. ');
  return undefined;
}

export const media = {
  poster: (event: string, w?: number) => `/api/events/${event}/poster${w ? `?w=${w}` : ''}`,
  clip: (event: string) => `/api/events/${event}/clip`,
  frame: (frame: string, w?: number) => `/api/frames/${frame}${w ? `?w=${w}` : ''}`,
  crop: (detection: string) => `/api/detections/${detection}/crop`,
  example: (example: string) => `/api/examples/${example}/crop`,
  snapshot: (camera: string, at: string) =>
    `/api/cameras/${camera}/snapshot?at=${encodeURIComponent(at)}`,
};
