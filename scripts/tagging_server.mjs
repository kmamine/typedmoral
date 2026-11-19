#!/usr/bin/env node
// Local server for the blind MoCa tagging page (release/tagging/moca_tagging_artifact.html, written
// by `python scripts/make_tagging_page.py --artifact`). It serves the page and saves every answer
// on this machine as soon as it is picked, so nothing has to be downloaded or emailed.
//
//   node scripts/tagging_server.mjs [port]          (default 8765)
//
// It listens on 127.0.0.1 only; open it from another computer through an SSH or VS Code port
// forward. The page lives under a random path (/t/<token>/) printed at start, which other users of
// a shared machine cannot guess. Answers go to release/tagging/answers/moca_factor_answers.json and
// .csv (gitignored); the CSV has the columns `make_tagging_page.py --import` reads.
// Environment: TAGGING_TOKEN fixes the token, TAGGING_OUT_DIR changes the answers folder (tests).
import http from "node:http";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { randomBytes } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PAGE = path.join(ROOT, "release", "tagging", "moca_tagging_artifact.html");
const OUT_DIR = process.env.TAGGING_OUT_DIR || path.join(ROOT, "release", "tagging", "answers");
const JSON_OUT = path.join(OUT_DIR, "moca_factor_answers.json");
const CSV_OUT = path.join(OUT_DIR, "moca_factor_answers.csv");
const PORT = Number(process.argv[2] || 8765);
const TOKEN = process.env.TAGGING_TOKEN || randomBytes(12).toString("hex");
const PREFIX = `/t/${TOKEN}`;
const MAX_BODY = 64 * 1024;

const fragment = readFileSync(PAGE, "utf8");
const config = JSON.parse(fragment.match(/id="config-data">([\s\S]*?)<\/script>/)[1]);
const stories = JSON.parse(fragment.match(/id="story-data">([\s\S]*?)<\/script>/)[1]);
const IDS = new Set(stories.map((s) => s.id));
const ALLOWED = Object.fromEntries(config.questions.map((q) => [q.field, new Set(["", ...q.choices.map((c) => c.value)])]));

let answers = existsSync(JSON_OUT) ? JSON.parse(readFileSync(JSON_OUT, "utf8")) : {};

function csvCell(v) {
  v = String(v ?? "");
  return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
}

function persist() {
  mkdirSync(OUT_DIR, { recursive: true });
  writeFileSync(JSON_OUT + ".tmp", JSON.stringify(answers, null, 1));
  renameSync(JSON_OUT + ".tmp", JSON_OUT);
  const rows = ["item_id,personal_force,causal_role,note"];
  for (const id of Object.keys(answers).sort()) {
    const a = answers[id];
    rows.push([id, a.personal_force, a.causal_role, a.note].map(csvCell).join(","));
  }
  writeFileSync(CSV_OUT + ".tmp", rows.join("\r\n") + "\r\n");
  renameSync(CSV_OUT + ".tmp", CSV_OUT);
}

// The page asks claude.use("db") for its store; this stand-in answers with the same two calls the
// page makes (collection("answers").get() and doc("answers/<id>").set(body)) over this server.
const SHIM = `<script>
(function () {
  var base = location.pathname.replace(/\\/$/, "") + "/api/answers";
  function call(method, url, body) {
    return fetch(url, {method: method, headers: {"Content-Type": "application/json"},
                       body: body ? JSON.stringify(body) : undefined, cache: "no-store"})
      .then(function (r) {
        if (!r.ok) throw {code: "unavailable", message: "HTTP " + r.status};
        return r.json();
      });
  }
  var db = {
    collection: function () {
      return {get: function () {
        return call("GET", base).then(function (all) {
          var docs = Object.keys(all).map(function (id) {
            return {id: id, exists: true, data: function () { return all[id]; }};
          });
          return {docs: docs, size: docs.length, empty: docs.length === 0};
        });
      }};
    },
    doc: function (p) {
      var id = p.split("/")[1];
      return {set: function (body) {
        return call("PUT", base + "/" + encodeURIComponent(id), body).then(function () {});
      }};
    }
  };
  window.claude = {use: function (name) { return Promise.resolve(name === "db" ? db : null); }};
})();
</script>`;

const split = fragment.indexOf("</style>") + "</style>".length;
const PAGE_HTML = "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
  + "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
  + "<style>body{margin:0}[hidden]{display:none!important}</style>"
  + fragment.slice(0, split) + SHIM + "</head><body>" + fragment.slice(split) + "</body></html>";

function send(res, status, type, body) {
  res.writeHead(status, { "Content-Type": type, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on("data", (c) => {
      size += c.length;
      if (size > MAX_BODY) { reject(new Error("too large")); req.destroy(); } else chunks.push(c);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

function clean(body) {
  if (!body || typeof body !== "object") return null;
  const out = {};
  for (const field of Object.keys(ALLOWED)) {
    const v = body[field] ?? "";
    if (!ALLOWED[field].has(v)) return null;
    out[field] = v;
  }
  if (typeof (body.note ?? "") !== "string" || (body.note ?? "").length > 5000) return null;
  out.note = body.note ?? "";
  out.updated = new Date().toISOString();
  return out;
}

const server = http.createServer(async (req, res) => {
  const p = new URL(req.url, "http://localhost").pathname;
  try {
    if ((p === PREFIX || p === PREFIX + "/") && req.method === "GET") return send(res, 200, "text/html; charset=utf-8", PAGE_HTML);
    if (p === PREFIX + "/api/answers" && req.method === "GET") return send(res, 200, "application/json", JSON.stringify(answers));
    const m = p.startsWith(PREFIX + "/api/answers/") ? decodeURIComponent(p.slice((PREFIX + "/api/answers/").length)) : null;
    if (m !== null && req.method === "PUT") {
      if (!IDS.has(m)) return send(res, 400, "application/json", '{"error":"unknown story"}');
      const body = clean(JSON.parse(await readBody(req)));
      if (!body) return send(res, 400, "application/json", '{"error":"invalid answer"}');
      answers[m] = body;
      persist();
      return send(res, 200, "application/json", '{"ok":true}');
    }
    return send(res, 404, "text/plain; charset=utf-8", "Not found");
  } catch (e) {
    return send(res, 400, "application/json", '{"error":"bad request"}');
  }
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`MoCa tagging page: http://localhost:${PORT}${PREFIX}/`);
  console.log(`Answers saved to ${CSV_OUT}`);
});
