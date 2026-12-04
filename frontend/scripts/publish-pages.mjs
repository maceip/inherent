import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendDir = path.resolve(__dirname, '..');
const distDir = path.resolve(frontendDir, 'dist');
const docsDir = path.resolve(frontendDir, '../docs');
const docsAssetsOut = path.resolve(docsDir, 'inspector-assets');

if (!fs.existsSync(distDir)) {
  throw new Error(`Missing build output at ${distDir}. Run "npm run build" first.`);
}

// Clean previous inspector bundle without touching docs/assets/inherent.onnx or markdown docs
fs.rmSync(docsAssetsOut, { recursive: true, force: true });
fs.mkdirSync(docsAssetsOut, { recursive: true });

// Copy index.html and favicon.svg to docs/ root (clobbering previous docs/index.html)
fs.copyFileSync(path.join(distDir, 'index.html'), path.join(docsDir, 'index.html'));
if (fs.existsSync(path.join(distDir, 'favicon.svg'))) {
  fs.copyFileSync(path.join(distDir, 'favicon.svg'), path.join(docsDir, 'favicon.svg'));
}

// Copy hashed JS/CSS bundle into docs/inspector-assets/
const distAssets = path.join(distDir, 'inspector-assets');
if (fs.existsSync(distAssets)) {
  for (const entry of fs.readdirSync(distAssets)) {
    fs.copyFileSync(path.join(distAssets, entry), path.join(docsAssetsOut, entry));
  }
}

console.log(`Published 4-tab Conformer Inspector to ${docsDir}`);
