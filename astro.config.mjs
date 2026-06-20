// @ts-check
import { defineConfig } from 'astro/config';

// https://astro.build/config
export default defineConfig({
  // GitHub Pages PROJECT site: served at https://alanhsiu.github.io/cuda-prep/
  // `site` is the user/org Pages origin; `base` is the repo name.
  site: 'https://alanhsiu.github.io',
  base: '/cuda-prep',
  markdown: {
    shikiConfig: {
      // Readable code blocks with a dark theme that fits the custom palette.
      theme: 'github-dark-dimmed',
      wrap: false,
    },
  },
});
