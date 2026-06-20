# Deploy

Status: **✅ LIVE.** Site published to GitHub Pages via the official Astro Actions workflow.

## Summary

| Item              | Value                                                        |
| ----------------- | ----------------------------------------------------------- |
| Repo URL          | https://github.com/Alanhsiu/cuda-prep (public)              |
| Live URL          | https://alanhsiu.github.io/cuda-prep/                       |
| Hosting           | GitHub Pages, source = **GitHub Actions** (no branch build) |
| Workflow          | `.github/workflows/deploy.yml` (official `withastro/action@v3` + `actions/deploy-pages@v4`) |
| `astro.config.mjs`| `site: 'https://alanhsiu.github.io'`, `base: '/cuda-prep'`  |
| Last deploy run   | `Deploy to GitHub Pages` #27865868643 — **success** (build 21s, deploy 10s) |

## What was done (all automated, completed)

- ✅ **Pricing & quantity claims removed.** The product page (`src/pages/product.astro`)
  has no `$` amounts, no `$49`, no `lifetime`, no `50+`/preview-count claims. It now
  describes the **CUDA Interview Problem Bank** as a free, growing collection
  ("Free & growing", "Full bank coming soon"). Verified clean in both `src/` and the
  built `dist/`, and on the live pages (`/` and `/product/`).
- ✅ **DRAFT / "NEEDS EXPERT REVIEW" banners left untouched** (still on all technical pages).
- ✅ `astro.config.mjs` configured for the Pages **project site** (`site` + `base`).
- ✅ Official Astro Pages workflow at `.github/workflows/deploy.yml` with
  `permissions: contents: read, pages: write, id-token: write`.
- ✅ `npm run build` passes clean (19 pages, no errors).
- ✅ Committed to `main` and pushed.
- ✅ **Public repo created** with `gh repo create Alanhsiu/cuda-prep --public` (the
  remote `origin` was already set locally), then `git push -u origin main`.
- ✅ **Pages enabled** — method that worked: `gh api --method POST repos/Alanhsiu/cuda-prep/pages -f build_type=workflow`
  (POST succeeded on the first try; PUT fallback was not needed).
- ✅ Deploy workflow ran on push and went **green**; live site returns **HTTP 200**.

## Verification

- `curl -I https://alanhsiu.github.io/cuda-prep/` → `200`, title
  "CUDA Interview Prep — Land your GPU engineering role".
- `https://alanhsiu.github.io/cuda-prep/product/` → `200`, shows "Free & growing" /
  "Full bank coming soon", no price/count.

## Anything you still need to do manually

**Nothing.** Repo is public, Pages is enabled (source = GitHub Actions), and the site is
live. Future pushes to `main` redeploy automatically.

Note: the workflow logs a harmless annotation that "Node.js 20 is deprecated" — it does
not affect the build/deploy and can be ignored (or bumped later via `node-version: 24`
in the `withastro/action` step).
