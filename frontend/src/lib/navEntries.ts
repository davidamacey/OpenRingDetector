import type { IconName } from './components/ui/iconRegistry';

export interface NavGroup {
  label: string;
  items: { href: string; label: string; icon: IconName }[];
}

export const NAV: NavGroup[] = [
  {
    label: 'House',
    items: [
      { href: '/', label: 'Overview', icon: 'layout-dashboard' },
      { href: '/timeline', label: 'Timeline', icon: 'film' },
      { href: '/visits', label: 'Visits', icon: 'wallet' },
    ],
  },
  {
    label: 'Recognition',
    items: [
      { href: '/known', label: 'Known', icon: 'car' },
      { href: '/alerts', label: 'Alerts', icon: 'bell' },
    ],
  },
  { label: 'System', items: [{ href: '/system', label: 'Setup', icon: 'settings' }] },
];

/** The nav entry a path belongs to; an event is part of the timeline. */
export function currentEntry(pathname: string): string {
  if (pathname === '/') return '/';
  const path = pathname.startsWith('/events/') ? '/timeline' : pathname;
  return (
    NAV.flatMap((g) => g.items).find((i) => i.href !== '/' && path.startsWith(i.href))?.href ?? ''
  );
}
