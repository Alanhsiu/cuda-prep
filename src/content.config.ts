import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

// Blog articles — funnel content (free, public).
const blog = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/blog' }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    pubDate: z.coerce.date(),
    updatedDate: z.coerce.date().optional(),
    author: z.string().default('CUDA Interview Prep'),
    tags: z.array(z.string()).default([]),
    // Every CUDA piece is an unverified draft until the expert reviews it.
    draft: z.boolean().default(true),
    order: z.number().default(0),
  }),
});

// Paid-product sample problems — the "CUDA Interview Problem Bank".
const problems = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/problems' }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    number: z.number(),
    difficulty: z.enum(['Easy', 'Medium', 'Hard']),
    topic: z.string(),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(true),
  }),
});

export const collections = { blog, problems };
