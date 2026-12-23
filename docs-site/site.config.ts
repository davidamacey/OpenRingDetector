/**
 * Single site-identity module.
 *
 * Every project-specific value (name, repo, URLs, nav/footer links, sibling
 * cross-links, landing-page quick start) lives here so this whole docs-site/
 * directory stays a clone of the shared docs framework: a sibling project
 * edits ONLY this file, the data JSONs under `src/data/`, `docs/**`, and
 * `static/img/**`.
 *
 * Nothing here is client-only code (no browser APIs, no JSX) so it can be
 * imported by both `docusaurus.config.ts` (Node.js, build time) and React
 * components (browser, via `@site/site.config`).
 */

export type SiteLink = {label: string; to?: string; href?: string};
export type SiteLinkGroup = {title: string; items: SiteLink[]};

const githubRepo = 'https://github.com/davidamacey/OpenRingDetector';

export const siteConfig = {
  title: 'OpenRingDetector',
  tagline:
    'Self-hosted monitoring for Ring cameras: known visitors, visits to pay, wildlife, snow and accidents',
  favicon: 'img/favicon.svg',
  logo: 'img/logo.svg',

  // GitHub Pages deployment target.
  organizationName: new URL(githubRepo).pathname.split('/')[1],
  projectName: 'OpenRingDetector',
  url: 'https://davidamacey.github.io',
  baseUrl: '/OpenRingDetector/',

  githubRepo,
  editUrlBase: `${githubRepo}/tree/main/docs-site/`,

  license: 'AGPL-3.0-or-later',
  copyrightHolder: 'OpenRingDetector contributors',

  // Short labels above the landing-page title.
  heroBadges: ['AGPL-3.0', 'Self-hosted', 'No graphics card needed'],

  // Optional walkthrough image under the tagline. Null hides it.
  heroDemo: null as {src: string; alt: string} | null,

  announcementBar: {
    id: 'trusted-network',
    content:
      'OpenRingDetector is made for a <b>trusted network</b> and is not a safety system. ' +
      '<a href="/OpenRingDetector/docs/operations/security">Read the security notes</a>.',
    backgroundColor: '#2a1a1a',
    textColor: '#f5b5b5',
  },

  // Landing-page quick start (rendered by src/components/QuickStart).
  quickStart: {
    intro:
      'On Linux with Docker: clone, run the setup script and open the app on port 9554. ' +
      'It builds the images, downloads the models (about 200 MB) and starts everything.',
    command:
      `git clone ${githubRepo}.git\n` +
      'cd OpenRingDetector\n' +
      './setup-openringdetector.sh',
    guideLabel: 'Full installation guide',
    guidePath: '/docs/getting-started/install',
  },

  // The "How it works" section's closing link.
  howItWorksMore: {
    prefix: 'See what happens to each clip in',
    label: 'how it works',
    to: '/docs/architecture/how-it-works',
  },

  navbar: {
    title: 'OpenRingDetector',
    items: [
      {to: '/docs/getting-started/introduction', position: 'left' as const, label: 'Docs'},
      {to: '/docs/guides/alerts', position: 'left' as const, label: 'Alerts'},
      {to: '/docs/configuration/settings', position: 'left' as const, label: 'Settings'},
      {to: '/docs/architecture/how-it-works', position: 'left' as const, label: 'How it works'},
      {href: githubRepo, position: 'right' as const, label: 'GitHub'},
    ],
  },

  footerLinkGroups: [
    {
      title: 'Documentation',
      items: [
        {label: 'Getting Started', to: '/docs/getting-started/introduction'},
        {label: 'Settings', to: '/docs/configuration/settings'},
        {label: 'Security', to: '/docs/operations/security'},
        {label: 'Troubleshooting', to: '/docs/operations/troubleshooting'},
      ],
    },
    {
      title: 'Project',
      items: [
        {label: 'GitHub Issues', href: `${githubRepo}/issues`},
        {label: 'GitHub Repository', href: githubRepo},
        {label: 'Licence and credits', to: '/docs/about/license-and-credits'},
      ],
    },
    {
      title: 'Related projects',
      items: [
        {label: 'OpenAudio', href: 'https://github.com/davidamacey/OpenAudio'},
        {label: 'OpenSpeakers', href: 'https://github.com/attevon-llc/OpenSpeakers'},
        {label: 'OpenProcessor', href: 'https://github.com/davidamacey/OpenProcessor'},
      ],
    },
  ] satisfies SiteLinkGroup[],
};

export type SiteConfig = typeof siteConfig;
