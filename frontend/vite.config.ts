import fs from 'node:fs';
import path from 'node:path';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';
import type { Plugin } from 'vite';

/** Serve ../docs/assets/* at /assets/* during local Vite dev so inherent.onnx loads seamlessly */
function serveDocsAssetsPlugin(): Plugin {
  const docsAssetsDir = path.resolve(import.meta.dirname, '../docs/assets');
  return {
    name: 'serve-inherent-docs-assets',
    configureServer(server) {
      server.middlewares.use('/assets', (req, res, next) => {
        const cleanUrl = (req.url || '').split('?')[0].replace(/^\/+/, '');
        if (!cleanUrl) return next();
        const candidate = path.resolve(docsAssetsDir, cleanUrl);
        if (!candidate.startsWith(docsAssetsDir) || !fs.existsSync(candidate) || !fs.statSync(candidate).isFile()) {
          return next();
        }
        if (candidate.endsWith('.json')) {
          res.setHeader('Content-Type', 'application/json; charset=utf-8');
        } else if (candidate.endsWith('.onnx')) {
          res.setHeader('Content-Type', 'application/octet-stream');
        }
        fs.createReadStream(candidate).pipe(res);
      });
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react(), serveDocsAssetsPlugin()],
  build: {
    assetsDir: 'inspector-assets',
  },
});
