import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';
import starlightPydocs, { pydocsSidebarGroup } from 'starlight-pydocs';

export default defineConfig({
  markdown: { remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex] },
  integrations: [
    starlight({
      title: 'vmfstream',
      description: 'Online story discovery with a memory of von Mises-Fisher nodes. Nothing is trained while it reads.',
      logo: { src: './src/assets/logo.svg', replacesTitle: false },
      customCss: ['katex/dist/katex.min.css', './src/styles/custom.css'],
      expressiveCode: { defaultProps: { wrap: true } },
      plugins: [starlightPydocs({ packages: [{ name: 'vmfstream', search: ['../src'] }] })],
      sidebar: [
        { label: 'Getting started', items: ['getting-started/installation', 'getting-started/quickstart'] },
        {
          label: 'How it works',
          items: [
            'concepts/overview', 'concepts/primer', 'concepts/projection', 'concepts/state', 'concepts/reading',
            'concepts/writing', 'concepts/time', 'concepts/operations', 'concepts/hyperparameters',
          ],
        },
        {
          label: 'Guides',
          items: [
            'guides/reading-a-stream', 'guides/retrieval', 'guides/timelines', 'guides/parts', 'guides/explorer',
            { label: 'Open the explorer ↗', link: '/explorer/' }, 'guides/evaluation',
          ],
        },
        { label: 'Background', items: ['background/paper', 'background/roadmap'] },
        { label: 'API reference', items: [pydocsSidebarGroup] },
      ],
    }),
  ],
});
