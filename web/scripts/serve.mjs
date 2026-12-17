// Serve the static export (web/out) the way a static host would, optionally
// under a sub-path. Usage: node scripts/serve.mjs [--base /stocksense] [--port 4173]
// Unknown paths get out/404.html with status 404.
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};
const base = (arg("--base", process.env.NEXT_PUBLIC_BASE_PATH ?? "") || "").replace(/\/$/, "");
const port = Number(arg("--port", "4173"));
const root = resolve(fileURLToPath(new URL("..", import.meta.url)), "out");

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".woff2": "font/woff2",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
};

function send(res, file, status = 200) {
  const type = TYPES[extname(file)] ?? "application/octet-stream";
  const immutable = file.includes(`${"/_next/static/"}`);
  res.writeHead(status, {
    "Content-Type": type,
    "Cache-Control": immutable ? "public, max-age=31536000, immutable" : "no-cache",
  });
  createReadStream(file).pipe(res);
}

if (!existsSync(root)) {
  console.error(`No build at ${root}. Run \`make web\` first.`);
  process.exit(1);
}

createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://localhost");
  let path = decodeURIComponent(url.pathname);
  if (base) {
    if (path === "/" || path === base) {
      res.writeHead(302, { Location: `${base}/` });
      res.end();
      return;
    }
    if (!path.startsWith(`${base}/`)) return send(res, join(root, "404.html"), 404);
    path = path.slice(base.length);
  }
  const file = normalize(join(root, path));
  if (!file.startsWith(root)) return send(res, join(root, "404.html"), 404);
  if (existsSync(file) && statSync(file).isDirectory()) {
    const index = join(file, "index.html");
    if (existsSync(index)) {
      if (!path.endsWith("/")) {
        res.writeHead(301, { Location: `${base}${path}/${url.search}` });
        res.end();
        return;
      }
      return send(res, index);
    }
  }
  if (existsSync(file) && statSync(file).isFile()) return send(res, file);
  if (existsSync(`${file}.html`)) return send(res, `${file}.html`);
  return send(res, join(root, "404.html"), 404);
}).listen(port, () => {
  console.log(`StockSense: http://localhost:${port}${base}/`);
});
