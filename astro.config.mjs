// @ts-check
import { defineConfig } from 'astro/config';

// https://astro.build/config
export default defineConfig({
  // NOTE: When deploying, set `site` to your final URL, e.g.
  //   site: 'https://your-username.github.io',
  // and (for GitHub Pages project sites) set `base: '/repo-name'`.
  // For Vercel / a custom domain at the root, `site` is enough and no `base` is needed.
  site: 'https://example.com',
  markdown: {
    shikiConfig: {
      // Readable code blocks with a dark theme that fits the custom palette.
      theme: 'github-dark-dimmed',
      wrap: false,
    },
  },
});
