import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number.parseInt(process.env.PORT || "8080", 10);
const WEB_ROOT = path.resolve(__dirname, "live2d_hakimi");
const STUDIO_ROOT = path.resolve(WEB_ROOT, "studio");
const LAYERS_ROOT = path.resolve(WEB_ROOT, "assets", "layers");
const HANDS_ROOT = path.resolve(WEB_ROOT, "assets", "hands");
const LAYERS_META_FILE = path.resolve(WEB_ROOT, "assets", "layers_meta.json");

const SECURITY_HEADERS = {
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "no-referrer",
  "Permissions-Policy": "camera=(self)",
};

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".task": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
};

const GZIP_MIN_LENGTH = 1024;
const COMPRESSIBLE_TYPES = new Set([
  "text/html",
  "text/plain",
  "text/css",
  "text/javascript",
  "application/javascript",
  "application/json",
  "application/wasm",
  "application/octet-stream",
  "image/svg+xml",
]);

function isWithinDir(filePath, dirPath) {
  return filePath === dirPath || filePath.startsWith(dirPath + path.sep);
}

function resolveAllowedFile(pathname) {
  if (pathname === "/assets/layers_meta.json") {
    return { filePath: LAYERS_META_FILE, cacheControl: "public, max-age=86400" };
  }

  if (pathname.startsWith("/assets/layers/")) {
    const rel = pathname.slice("/assets/layers/".length);
    const candidate = path.resolve(LAYERS_ROOT, rel);
    if (!isWithinDir(candidate, LAYERS_ROOT)) return null;
    return { filePath: candidate, cacheControl: "public, max-age=86400" };
  }

  if (pathname.startsWith("/assets/hands/")) {
    const rel = pathname.slice("/assets/hands/".length);
    const candidate = path.resolve(HANDS_ROOT, rel);
    if (!isWithinDir(candidate, HANDS_ROOT)) return null;
    return { filePath: candidate, cacheControl: "public, max-age=86400" };
  }

  if (pathname.startsWith("/studio/")) {
    let rel = pathname.slice("/studio/".length);
    if (rel === "" || rel.endsWith("/")) {
      rel += "index.html";
    }
    const candidate = path.resolve(STUDIO_ROOT, rel);
    if (!isWithinDir(candidate, STUDIO_ROOT)) return null;
    const isVendor = pathname.startsWith("/studio/vendor/");
    return {
      filePath: candidate,
      cacheControl: isVendor ? "public, max-age=86400" : "public, max-age=300",
    };
  }

  return null;
}

function sendText(res, statusCode, body, extraHeaders = {}) {
  const buf = Buffer.from(body, "utf-8");
  res.writeHead(statusCode, {
    ...SECURITY_HEADERS,
    "Content-Type": "text/plain; charset=utf-8",
    "Content-Length": buf.length,
    ...extraHeaders,
  });
  res.end(buf);
}

const server = http.createServer((req, res) => {
  const method = req.method || "GET";
  if (method !== "GET" && method !== "HEAD") {
    sendText(res, 405, "Method Not Allowed\n", { Allow: "GET, HEAD" });
    return;
  }

  let pathname;
  try {
    const parsed = new URL(req.url || "/", "http://localhost");
    pathname = decodeURIComponent(parsed.pathname);
  } catch {
    sendText(res, 400, "Bad Request\n");
    return;
  }

  if (pathname.includes("\0")) {
    sendText(res, 400, "Bad Request\n");
    return;
  }

  if (pathname === "/healthz") {
    res.writeHead(200, {
      ...SECURITY_HEADERS,
      "Content-Type": "text/plain",
      "Content-Length": 3,
      "Cache-Control": "no-store",
    });
    res.end(method === "HEAD" ? undefined : "ok\n");
    return;
  }

  if (pathname === "/" || pathname === "/studio") {
    res.writeHead(302, {
      ...SECURITY_HEADERS,
      Location: "/studio/",
      "Content-Length": 0,
    });
    res.end();
    return;
  }

  const resolved = resolveAllowedFile(pathname);
  if (!resolved) {
    sendText(res, 404, "Not Found\n");
    return;
  }

  fs.stat(resolved.filePath, (statErr, stat) => {
    if (statErr) {
      sendText(res, 404, "Not Found\n");
      return;
    }

    if (stat.isDirectory()) {
      const indexFile = path.join(resolved.filePath, "index.html");
      fs.stat(indexFile, (idxErr, idxStat) => {
        if (idxErr || !idxStat.isFile()) {
          sendText(res, 404, "Not Found\n");
          return;
        }
        serveFile(req, res, method, indexFile, idxStat, resolved.cacheControl);
      });
      return;
    }

    if (!stat.isFile()) {
      sendText(res, 404, "Not Found\n");
      return;
    }

    serveFile(req, res, method, resolved.filePath, stat, resolved.cacheControl);
  });
});

function serveFile(req, res, method, filePath, stat, cacheControl) {
  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME_TYPES[ext] || "application/octet-stream";
  const baseMime = contentType.split(";")[0].trim();
  const etag = `W/"${stat.size.toString(16)}-${Math.floor(stat.mtimeMs).toString(16)}"`;
  const lastModified = stat.mtime.toUTCString();

  const headers = {
    ...SECURITY_HEADERS,
    "Content-Type": contentType,
    "Cache-Control": cacheControl,
    ETag: etag,
    "Last-Modified": lastModified,
  };

  if (
    req.headers["if-none-match"] === etag ||
    req.headers["if-modified-since"] === lastModified
  ) {
    res.writeHead(304, headers);
    res.end();
    return;
  }

  const acceptEncoding = String(req.headers["accept-encoding"] || "");
  const compressible =
    stat.size >= GZIP_MIN_LENGTH && COMPRESSIBLE_TYPES.has(baseMime);
  const useGzip = compressible && /\bgzip\b/i.test(acceptEncoding);

  if (compressible) {
    headers.Vary = "Accept-Encoding";
  }

  if (method === "HEAD") {
    if (useGzip) {
      headers["Content-Encoding"] = "gzip";
    } else {
      headers["Content-Length"] = stat.size;
    }
    res.writeHead(200, headers);
    res.end();
    return;
  }

  const stream = fs.createReadStream(filePath);
  stream.on("error", () => {
    if (!res.headersSent) {
      sendText(res, 500, "Internal Server Error\n");
    } else {
      res.destroy();
    }
  });

  if (useGzip) {
    headers["Content-Encoding"] = "gzip";
    res.writeHead(200, headers);
    const gzip = zlib.createGzip({ level: 5 });
    stream.pipe(gzip).pipe(res);
  } else {
    headers["Content-Length"] = stat.size;
    res.writeHead(200, headers);
    stream.pipe(res);
  }
}

server.listen(PORT, "0.0.0.0", () => {
  console.log(`Hakimi Live2D Studio server listening on http://0.0.0.0:${PORT}`);
});

for (const signal of ["SIGTERM", "SIGINT"]) {
  process.on(signal, () => {
    server.close(() => process.exit(0));
  });
}
