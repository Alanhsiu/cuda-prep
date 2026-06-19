# CUDA Interview Prep

A 100% static content + digital-product site for teaching GPU/CUDA programming and
CUDA technical-interview preparation. Built with **Astro + TypeScript**. No backend,
no database, no server — deployable for free on Vercel or GitHub Pages.

> ⚠️ **All technical/CUDA content is a DRAFT pending expert review.** Every article
> and every problem solution renders a "NEEDS EXPERT REVIEW" banner. See
> [`REVIEW_NEEDED.md`](./REVIEW_NEEDED.md) before publishing anything.

---

## Quick start

This project needs **Node.js 18+** (developed on Node 26) and npm.

```bash
npm install      # install dependencies
npm run dev      # start the dev server at http://localhost:4321
npm run build    # type-check content + build the static site into dist/
npm run preview  # preview the production build locally
```

`npm run build` must complete with no errors — that's the definition of done.

---

## What's in here

| Route                       | What it is                                                        |
| --------------------------- | ----------------------------------------------------------------- |
| `/`                         | Landing page: value prop, who it's for, what you get, email capture |
| `/blog`                     | Index of the 5 free draft articles                                |
| `/blog/[slug]`              | A single article (renders the draft banner + email capture)       |
| `/product`                  | Paid-product page for the "CUDA Interview Problem Bank" + pricing  |
| `/problem-bank`             | Index of the 10 sample/preview problems                           |
| `/problem-bank/[slug]`      | A single problem (statement, hints, solution, code, perf notes)   |

### Articles (free funnel content)

1. Memory Coalescing
2. Shared Memory & Bank Conflicts
3. Occupancy & Warp Divergence
4. Top 15 CUDA Interview Questions
5. Profiling with Nsight Compute & Systems

### Problem bank (paid-product sample, 10 drafts)

Vector Add · SAXPY · Parallel Reduction · Matrix Transpose · Tiled Matrix Multiply ·
Histogram · Prefix Sum / Scan · 1D Stencil · Dot Product · Softmax

---

## Project structure

```
cuda-prep/
├── astro.config.mjs          # Astro config (set `site`/`base` before deploy)
├── tsconfig.json
├── package.json
├── src/
│   ├── content.config.ts     # Content collections schema (blog + problems)
│   ├── content/
│   │   ├── blog/             # 5 article .md files (frontmatter + body)
│   │   └── problems/         # 10 problem .md files
│   ├── components/
│   │   ├── DraftBanner.astro # the "NEEDS EXPERT REVIEW" banner
│   │   ├── Header.astro
│   │   ├── Footer.astro
│   │   └── EmailCapture.astro# static email form (TODO: wire to provider)
│   ├── layouts/
│   │   └── BaseLayout.astro
│   ├── pages/                # routes (see table above)
│   └── styles/
│       └── global.css        # custom theme (dark-first, light-mode friendly)
├── README.md
├── PROGRESS.md               # running build log + final SUMMARY
└── REVIEW_NEEDED.md          # decisions to verify + prioritized TODO
```

The draft banner is rendered by the **page templates** (`blog/[...slug].astro` and
`problem-bank/[...slug].astro`), so it appears on every article and every solution
automatically — you do not add it to the Markdown.

---

## How to add a new article

1. Create `src/content/blog/06-your-topic.md`.
2. Add frontmatter (see schema in `src/content.config.ts`):

   ```yaml
   ---
   title: "Your Title"
   description: "One-sentence summary for cards and SEO."
   pubDate: 2026-06-19
   author: "CUDA Interview Prep"
   tags: ["tag-a", "tag-b"]
   draft: true
   order: 6
   ---
   ```

3. Write the body in Markdown starting at `##` (no top-level `#` — the template
   renders the title). Use ` ```cpp ` fences for CUDA code. **Do not** add a draft
   banner; the template adds it.
4. `npm run dev` — it appears on `/blog` and `/` automatically (sorted by `order`).

### How to add a problem

Same idea in `src/content/problems/`. Frontmatter fields: `title`, `description`,
`number`, `difficulty` (`Easy` | `Medium` | `Hard`), `topic`, `tags`, `draft`.
Follow the section layout used by the existing problems (Problem Statement →
Constraints → Hints → Solution Approach → Annotated CUDA Code → Performance Notes →
Interview Follow-ups).

---

## Deploy for free

This is a fully static site (`output: "static"`), so any static host works.

### Vercel (recommended, custom domain at root)

1. Push the repo to GitHub.
2. Import it at [vercel.com/new](https://vercel.com/new). Vercel auto-detects Astro
   (build `npm run build`, output `dist`).
3. In `astro.config.mjs`, set `site` to your final URL. No `base` needed at the root.

### GitHub Pages

1. In `astro.config.mjs` set:
   - `site: 'https://<username>.github.io'`
   - for a project site (repo not named `<username>.github.io`): `base: '/<repo-name>'`
2. Add the official Astro GitHub Pages action (`withastro/action`) in
   `.github/workflows/deploy.yml`, or run `npm run build` and publish `dist/` to the
   `gh-pages` branch.
3. Enable Pages → "GitHub Actions" in repo settings.

> The internal links use `import.meta.env.BASE_URL`, so they already respect a
> configured `base` — set `base` once and links resolve correctly on Pages.

---

## Wiring up the email form & checkout (later)

Both are intentionally static placeholders with `TODO` comments:

- **Email capture** (`src/components/EmailCapture.astro`): point the `<form action>`
  at a hosted provider (Buttondown or ConvertKit) — no backend required.
- **Checkout** (`src/pages/product.astro`): replace the CTA `href` with a hosted
  checkout link (Gumroad / Lemon Squeezy / Stripe Payment Link).

---

## License / status

First-draft asset for review. Technical accuracy is **not yet verified** — treat all
CUDA content as unreviewed until the banners are removed.
