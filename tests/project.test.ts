import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";
import { analyzeProject, initProject, projectStatus, searchProject } from "@indexed/core";
import { OMNI, type ProjectEncoder } from "../packages/core/src/project-encoder.js";
import { windows } from "../packages/core/src/project-media.js";
import { SETTINGS, SNAPSHOT } from "../packages/core/src/project-snapshot.js";

function fixture(t: TestContext) {
  const parent = fs.mkdtempSync(path.join(os.tmpdir(), "indexed-project-"));
  t.after(() => fs.rmSync(parent, { recursive: true, force: true }));
  const root = path.join(parent, "project");
  fs.mkdirSync(root);
  const finished = initProject(root, 64);
  const cfg = { ...finished.config, tracks: ["text"] };
  const writeSettings = (dim: number) => fs.writeFileSync(path.join(root, SETTINGS), JSON.stringify({ ...cfg, dimension: dim }));
  writeSettings(64);
  const calls: string[] = [];
  const encoder: ProjectEncoder = {
    async info() { return { model: OMNI, dimensions: [64, 256], fingerprint: "a".repeat(64) }; },
    async encode(input, space, scope) {
      assert.ok(scope.remainingMS > 0);
      assert.equal(input.type, "text");
      calls.push(input.data);
      const vec = Buffer.alloc(space.dimension * 4);
      vec.writeFloatLE(1, input.data.includes("blue") ? 4 : 0);
      return vec.toString("base64");
    },
  };
  const index = path.join(root, SNAPSHOT);
  return { root, parent, calls, encoder, index, writeSettings };
}

test("overlap reaches the final partial window and preserves the earlier full-window boundary", () => {
  const slices = [...windows(562.183, { clipSeconds: 14, strideSeconds: 10, frames: 4, tracks: ["audio"] })];
  assert.equal(slices.length, 57);
  assert.deepEqual(slices[35], { start: 350, end: 364 });
  assert.deepEqual(slices.at(-1), { start: 560, end: 562.183 });
});

test("local query reopens the single file with zvec, respects nested projects, and handles a moved project", async t => {
  const { root, parent, encoder, calls, index } = fixture(t);
  const folder = path.join(root, "edits");
  fs.mkdirSync(folder);
  fs.writeFileSync(path.join(root, "a.txt"), "red");
  fs.writeFileSync(path.join(folder, "蓝色.md"), "blue scene");
  fs.writeFileSync(path.join(folder, ".private.txt"), "unrelated");
  const nested = path.join(root, "nested");
  fs.mkdirSync(nested);
  initProject(nested, 256);
  fs.writeFileSync(path.join(nested, "other.txt"), "other project");
  if (process.platform !== "win32") fs.symlinkSync(path.join(nested, "other.txt"), path.join(root, "link.txt"));
  assert.equal((await analyzeProject(folder, { encoder })).encoded, 2);
  const before = fs.readFileSync(index);
  assert.ok(!before.includes(Buffer.from(root)));
  assert.ok(!before.includes(Buffer.from("blue scene")));
  const rescan = await analyzeProject(root, { encoder });
  assert.equal(rescan.reusedFiles, 2);
  assert.equal(rescan.written, false);
  assert.equal(calls.length, 2);
  const hit = await searchProject(folder, { text: "blue" }, { encoder, track: "text", limit: 1 });
  assert.equal(hit.results[0]?.path, "edits/蓝色.md");
  assert.equal(hit.results[0]?.cosine, 1);
  assert.equal((await searchProject(folder, { text: "blue" }, { encoder, track: "audio" })).results.length, 0);
  fs.writeFileSync(path.join(root, "a.txt"), "another red");
  assert.equal((await searchProject(root, { text: "red" }, { encoder })).hiddenStaleFiles, 1);
  const change = await analyzeProject(root, { encoder });
  assert.equal(change.encoded, 1);
  assert.equal(change.reusedFiles, 1);
  const moved = path.join(parent, "移走");
  fs.renameSync(root, moved);
  assert.equal((await searchProject(moved, { text: "blue" }, { encoder })).results[0]?.path, "edits/蓝色.md");
  fs.unlinkSync(path.join(moved, "edits", "蓝色.md"));
  assert.equal((await searchProject(moved, { text: "blue" }, { encoder })).results.length, 1);
  assert.equal(projectStatus(moved).staleFiles, 1);
});

test("dimensions, fingerprints, mixed vectors and interrupted writes cannot replace the live snapshot", async t => {
  const { root, encoder, index, writeSettings } = fixture(t);
  fs.writeFileSync(path.join(root, "one.txt"), "red");
  await analyzeProject(root, { encoder });
  const saved = fs.readFileSync(index);
  assert.throws(() => initProject(root, 256));
  writeSettings(256);
  assert.throws(() => projectStatus(root), /settings differ/);
  writeSettings(64);
  const other: ProjectEncoder = { ...encoder, async info() { return { fingerprint: "b".repeat(64), model: OMNI, dimensions: [64] }; } };
  await assert.rejects(searchProject(root, { text: "red" }, { encoder: other }), /fingerprint/);
  fs.writeFileSync(path.join(root, "two.txt"), "blue");
  await assert.rejects(analyzeProject(root, { encoder: other }), /fingerprint/);
  await assert.rejects(analyzeProject(root, { encoder: { ...encoder, async encode() { return "AAAA"; } } }), /dimension/);
  const controller = new AbortController();
  await assert.rejects(analyzeProject(root, { encoder, signal: controller.signal, progress: () => controller.abort() }));
  assert.deepEqual(fs.readFileSync(index), saved);
  assert.deepEqual(fs.readdirSync(root).filter(f => f.startsWith(SNAPSHOT)), [SNAPSHOT]);
  const damaged = Buffer.from(saved);
  damaged[25] = damaged[25]! ^ 1;
  fs.writeFileSync(index, damaged);
  assert.throws(() => projectStatus(root), /checksum/);
  await assert.rejects(analyzeProject(root, { encoder }), /checksum/);
  assert.deepEqual(fs.readFileSync(index), damaged);
});

test("invalid settings, no parent project, orphan lock and bad query are rejected", async t => {
  const { root, parent, encoder, index } = fixture(t);
  assert.throws(() => initProject(parent, 123));
  assert.throws(() => projectStatus(parent), /project init/);
  fs.writeFileSync(index + ".lock", "another writer");
  await assert.rejects(analyzeProject(root, { encoder }), /EEXIST/);
  assert.equal(fs.readFileSync(index + ".lock", "utf8"), "another writer");
  assert.ok(!fs.existsSync(index));
  await assert.rejects(searchProject(root, { text: "blue" }, { encoder, limit: -1 }), /limit/);
});

test("a private session reuses zvec, invalidates changed sources and never crosses snapshot identities", async t => {
  const { root, parent, encoder } = fixture(t);
  const original = process.env.INDEXED_PROJECT_SESSION_CACHE;
  process.env.INDEXED_PROJECT_SESSION_CACHE = path.join(parent, "session");
  t.after(() => {
    if (original === undefined) delete process.env.INDEXED_PROJECT_SESSION_CACHE;
    else process.env.INDEXED_PROJECT_SESSION_CACHE = original;
  });
  const file = path.join(root, "abc.txt");
  fs.writeFileSync(file, "blue");
  await analyzeProject(root, { encoder, timeoutMs: 7200000 });
  const run = () => searchProject(root, { text: "blue" }, { encoder });
  assert.equal((await run()).reusedSearchCache, false);
  const repeat = await run();
  assert.equal(repeat.reusedSearchCache, true);
  assert.equal(repeat.results[0]?.cosine, 1);
  fs.writeFileSync(file, "red only");
  assert.equal((await run()).results.length, 0);
  await analyzeProject(root, { encoder });
  const updated = await run();
  assert.equal(updated.reusedSearchCache, false);
  assert.equal(updated.results[0]?.cosine, 0);
});
