# Build Progress Log

A chronological log of what this autonomous build run did, in order.

## Environment setup
1. Inspected the project directory — it was empty. No `node`/`npm` on PATH.
2. Found Homebrew available; installed Node.js via `brew install node` →
   Node `v26.3.1`, npm `11.16.0`. Git `2.39.5` already present.

## Scaffolding (hand-written, no interactive generator)
3. Created `package.json` (Astro 5, type: module, dev/build/preview scripts).
4. Created `astro.config.mjs` — `output: static`, Shiki `github-dark-dimmed`
   theme, with deploy notes for `site`/`base`.
5. Created `tsconfig.json` extending `astro/tsconfigs/strict`.
6. Created `.gitignore` (node_modules, dist, .astro, .env, .DS_Store, editors).
7. Created `src/content.config.ts` — two content collections via the Astro 5
   glob loader: `blog` and `problems`, each with a Zod schema. `draft` defaults
   to `true` (everything starts unverified).

## Custom theme & components
8. Wrote `src/styles/global.css` — a hand-built theme (NOT a template): "warp
   green" accent, deep-slate dark mode (default) + a mirrored light mode via
   `prefers-color-scheme`, readable Shiki code blocks, cards, badges, hero,
   pricing, email-capture, and full prose typography (tables, blockquotes,
   `<details>`).
9. Built components: `DraftBanner.astro` (the "NEEDS EXPERT REVIEW" banner),
   `Header.astro`, `Footer.astro`, `EmailCapture.astro` (static form with a
   TODO to wire Buttondown/ConvertKit).
10. Built `layouts/BaseLayout.astro` (head/SEO meta, inline SVG favicon, header
    + footer shell).

## Pages
11. `src/pages/index.astro` — landing page: hero value prop, "who this is for"
    (3 cards), "what you get" (4 cards), latest-articles grid, email capture.
12. `src/pages/blog/index.astro` — article index (cards, tags, dates).
13. `src/pages/blog/[...slug].astro` — article template; renders the draft
    banner automatically + an email capture at the end.
14. `src/pages/product.astro` — paid "CUDA Interview Problem Bank" page: what's
    inside, $49 launch pricing card (TODO checkout), 3 preview problems.
15. `src/pages/problem-bank/index.astro` — problem index with difficulty/topic
    badges.
16. `src/pages/problem-bank/[...slug].astro` — problem template; renders the
    draft banner automatically.

> Design decision: the draft banner lives in the page templates, not the
> Markdown, so it always appears on every article and every solution and can't
> be forgotten.

## Content (generated in parallel by subagents, to strict format specs)
17. 5 draft blog articles (`src/content/blog/`), 1200–1700 words each incl. code:
    memory coalescing · shared memory & bank conflicts · occupancy & warp
    divergence · top 15 interview questions · profiling with Nsight.
18. 10 draft problems (`src/content/problems/`), each with the same 7-section
    layout (Statement, Constraints, Hints in `<details>`, Solution Approach,
    Annotated CUDA Code, Performance Notes, Interview Follow-ups):
    vector add · SAXPY · parallel reduction · matrix transpose · tiled matmul ·
    histogram · prefix-sum/scan · 1D stencil · dot product · softmax.

## Verification
19. `npm install` succeeded (esbuild platform binary confirmed working despite
    npm 11's allow-scripts notice).
20. `npm run build` — **clean, 19 pages built**, no errors.
21. Checked output: exactly 15 draft banners in `dist/` (5 articles + 10
    problems), `<details>` hint blocks render, Shiki `cpp` code blocks render.
22. Verified every problem contains all 7 required `##` sections and a valid
    `difficulty` enum value.

## Docs
23. Wrote `README.md` (run/build/deploy-free, structure, how to add content,
    form/checkout wiring TODOs).
24. Wrote this `PROGRESS.md` and `REVIEW_NEEDED.md`.

## Git
25. Initialized a local git repo and committed in logical chunks (scaffold,
    theme/components, pages, content, docs). Nothing pushed to any remote.

---

## SUMMARY — what to look at first when you're back

**Read this order:**

1. **`REVIEW_NEEDED.md`** — the prioritized list of CUDA-accuracy items to verify
   and decisions I made on your behalf. Start here.
2. **Run it:** `npm run dev`, open http://localhost:4321, click through `/`,
   `/blog`, a couple articles, `/product`, `/problem-bank`, a couple problems.
3. **Verify the CUDA technical content** (the only thing that truly needs your
   expert eye). Highest-stakes / most error-prone pieces to scrutinize first:
   - `src/content/problems/07-prefix-sum-scan.md` (Blelloch scan — easy to get
     index/sync details subtly wrong)
   - `src/content/problems/03-parallel-reduction.md` (warp-shuffle finish,
     bank-conflict claims)
   - `src/content/problems/04-matrix-transpose.md` (the `[32][33]` padding claim)
   - `src/content/problems/10-softmax.md` (two-pass numerical-stability logic)
   - `src/content/blog/03-occupancy-warp-divergence.md` (the "100% occupancy
     isn't the goal" nuance — make sure it matches how you'd say it)
4. **The two intentional placeholders** to wire up when you're ready:
   email form (`EmailCapture.astro`) and checkout (`product.astro`).

**Status:** `npm run build` is clean. All 8 deliverables exist. Every technical
piece carries the DRAFT banner. Nothing was deployed or pushed.

---

## Deploy run (2026-06-20) — pricing removal + GitHub Pages

26. **Removed all pricing & quantity claims.** Rewrote `src/pages/product.astro`
    to drop the $49/lifetime price card, the "50+ problems (10 in preview)"
    claim, and the "paid product"/"preview" framing — now a free, growing
    "CUDA Interview Problem Bank" with "Full bank coming soon" and an email
    capture. Neutralized related copy in `Header.astro` ("Pricing"→"About"),
    `Footer.astro`, `problem-bank/index.astro` ("paid bank"/"10 problems" →
    free, growing), the `content.config.ts` comment, and `README.md`.
    DRAFT / "NEEDS EXPERT REVIEW" banners left fully intact (verified 15 in dist).
27. **Configured `astro.config.mjs`** for the Pages project site:
    `site: 'https://alanhsiu.github.io'`, `base: '/cuda-prep'`.
28. **Added `.github/workflows/deploy.yml`** — official `withastro/action@v3`
    + `actions/deploy-pages@v4`, with `contents: read / pages: write /
    id-token: write`, on push to `main` (+ `workflow_dispatch`).
29. **Rebuilt clean** (19 pages, no errors); verified `dist/` has no pricing and
    that asset/links use the `/cuda-prep/` base.
30. Committed everything; set branch to `main`; pre-added `origin` =
    `https://github.com/Alanhsiu/cuda-prep.git`.
31. **BLOCKED on GitHub auth** — no `gh` login, no token, SSH key not authorized
    on GitHub. Could not create the repo, push, enable Pages, or watch the run.
    Wrote `DEPLOY.md` with the exact 2-minute steps to finish (Path A: `gh`,
    Path B: web UI + token).

### What YOU still need to do (see DEPLOY.md for exact commands)
- Authenticate to GitHub, create the public repo `Alanhsiu/cuda-prep`, and
  `git push -u origin main` (origin is already set).
- Enable Pages: `gh api --method POST repos/Alanhsiu/cuda-prep/pages -f build_type=workflow`
  (or Settings → Pages → Source → "GitHub Actions").
- Watch the deploy (`gh run watch`); confirm live at
  **https://alanhsiu.github.io/cuda-prep/**.

---

## Deploy run — 2026-06-20 (COMPLETED, fully automated)

The earlier "BLOCKED on GitHub auth" note (step 31) is now resolved: `gh` was
authenticated as **Alanhsiu** this run, so the deploy finished end-to-end. No
manual steps remain.

- **Verified** the prior pricing edits were correct in source AND built output
  (no `$`, `49`, `50+`, `lifetime`, or count claims; DRAFT banners intact).
- `npm run build` → clean, 19 pages.
- **Created the public repo:** `gh repo create Alanhsiu/cuda-prep --public`
  (remote `origin` already existed locally), then `git push -u origin main`.
- **Enabled Pages — method that worked:** `gh api --method POST
  repos/Alanhsiu/cuda-prep/pages -f build_type=workflow` (POST succeeded first
  try; PUT fallback not needed).
- **Deploy workflow** `#27865868643` ran on push → **green** (build 21s, deploy
  10s). Only annotation: harmless "Node.js 20 deprecated" warning.
- **Confirmed live:** `https://alanhsiu.github.io/cuda-prep/` → HTTP 200;
  `/cuda-prep/product/` → HTTP 200 with "Free & growing" / "Full bank coming
  soon" and no price/count.

**Repo:** https://github.com/Alanhsiu/cuda-prep (public)
**Live:** https://alanhsiu.github.io/cuda-prep/
**Manual steps remaining:** none.
