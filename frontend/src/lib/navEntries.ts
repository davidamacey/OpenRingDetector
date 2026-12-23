import type { IconName } from './components/ui/iconRegistry';

export interface NavItem {
  href: string;
  label: string;
  icon: IconName;
}

export interface NavGroup {
  label: string;
  items: NavItem[];
}

export const NAV: NavGroup[] = [
  {
    label: 'House',
    items: [
      { href: '/', label: 'Overview', icon: 'layout-dashboard' },
      { href: '/activity', label: 'Activity', icon: 'activity' },
      { href: '/visits', label: 'Visits', icon: 'wallet' },
    ],
  },
  { label: 'Find', items: [{ href: '/timeline', label: 'Timeline', icon: 'film' }] },
  {
    label: 'Teach',
    items: [
      { href: '/known', label: 'Known', icon: 'car' },
      { href: '/alerts', label: 'Alerts', icon: 'bell' },
    ],
  },
  { label: 'System', items: [{ href: '/system', label: 'Setup', icon: 'settings' }] },
];

/** The bottom bar of a phone; Alerts and Setup sit in its header instead. */
export const TABS = ['/', '/activity', '/visits', '/known', '/timeline'];

const ITEMS = NAV.flatMap((g) => g.items);
export const item = (href: string) => ITEMS.find((i) => i.href === href)!;

/**
 * The nav entry a path belongs to. A clip belongs to the entry it was opened from (`origin`),
 * and to the timeline when it was opened from outside.
 */
export function currentEntry(pathname: string, origin = ''): string {
  if (pathname === '/') return '/';
  if (pathname.startsWith('/events/')) return origin || '/timeline';
  return ITEMS.find((i) => i.href !== '/' && pathname.startsWith(i.href))?.href ?? '';
}
