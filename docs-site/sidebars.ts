import type {SidebarsConfig} from '@docusaurus/plugin-content-docs';

const sidebars: SidebarsConfig = {
  docsSidebar: [
    {
      type: 'category',
      label: 'Getting Started',
      items: [
        'getting-started/introduction',
        'getting-started/requirements',
        'getting-started/install',
        'getting-started/first-start',
      ],
    },
    {
      type: 'category',
      label: 'Guides',
      items: [
        'guides/alerts',
        'guides/known-visitors',
        'guides/house-state',
        'guides/descriptions',
        'guides/open-webui',
        'guides/faces',
        'guides/older-clips',
      ],
    },
    {
      type: 'category',
      label: 'Configuration',
      items: [
        'configuration/settings',
        'configuration/compose-files',
        'configuration/gpu',
        'configuration/remote-access',
        'configuration/storage',
      ],
    },
    {
      type: 'category',
      label: 'Architecture',
      items: ['architecture/how-it-works'],
    },
    {
      type: 'category',
      label: 'Operations',
      items: [
        'operations/commands',
        'operations/security',
        'operations/backup-restore',
        'operations/upgrading',
        'operations/troubleshooting',
      ],
    },
    {
      type: 'category',
      label: 'Developer guide',
      items: ['developer-guide/development', 'development/releasing'],
    },
    {
      type: 'category',
      label: 'About',
      items: ['about/status', 'about/license-and-credits'],
    },
  ],
};

export default sidebars;
