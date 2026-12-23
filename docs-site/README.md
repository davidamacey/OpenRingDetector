# OpenRingDetector docs site

Docusaurus 3 site (npm only; Node version in `.nvmrc`), published to
<https://davidamacey.github.io/OpenRingDetector/>.

```bash
cd docs-site
npm ci
npm start           # live-reloading dev server
npm run typecheck
npm run build       # fails on a broken link or anchor
```

It uses the same framework as the sister projects' docs sites: project values are in
`site.config.ts`, `src/data/*.json`, `docs/**` and `static/img/**`.

CI (`.github/workflows/docs.yml`) runs the type check and build on every change under `docs-site/`
and deploys to GitHub Pages from `main`. `node_modules/`, `build/` and `.docusaurus/` are
gitignored.

The site has no screenshots: the app's pages show the house it watches. Never add a picture of a real
camera, face, plate, clip or setup.
