import { withScan, type ProjectScope } from "./project-scope.js";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { createHash } from "node:crypto";
import { withOperation, type OperationOptions } from "@indexed/clients/operation";
import { putLocalVectors, queryLocalVectors, withLocalVectorSession, type VectorRecord } from "@indexed/clients/local-vectors";
import { loopbackEncoder, type ProjectEncoder, type Track } from "./project-encoder.js";
import { fileKind, mediaSlices } from "./project-media.js";
import {
  currentAsset, initProject, loadProject, openSnapshot, projectRoot, SETTINGS, SNAPSHOT, snapshotWriter, spaceOf,
  stamp, tracks, validRelative, values, type Asset, type ProjectConfig,
} from "./project-snapshot.js";

export { initProject };
type Request = OperationOptions & { encoder?: ProjectEncoder };
type Snapshot = NonNullable<ReturnType<typeof openSnapshot>>;
const skip = new Set(["node_modules", "__pycache__", "Adobe Premiere Pro Auto-Save", "Adobe Premiere Pro Video Previews",
  "Adobe Premiere Pro Audio Previews", "Media Cache", "Media Cache Files"]);
function discover(root: string, cfg: ProjectConfig, scope: ProjectScope) {
  const files: Pick<Asset, "path" | "stamp">[] = [];
  function walk(dir: string, prefix: string) {
    void scope.remainingMS;
    for (const x of fs.readdirSync(dir, { withFileTypes: true })) {
      if (x.name.startsWith(".") || x.isSymbolicLink()) continue;
      const full = path.join(dir, x.name), rel = prefix + x.name;
      if (x.isDirectory()) {
        if (!skip.has(x.name) && !fs.existsSync(path.join(full, SETTINGS))) walk(full, rel + "/");
        continue;
      }
      const kind = fileKind(x.name);
      if (!x.isFile() || !kind || !(cfg.tracks.includes(kind) || (kind === "video" && cfg.tracks.includes("audio")))) continue;
      if (!validRelative(rel)) throw new Error("Unsupported project filename " + rel);
      files.push({ path: rel, stamp: stamp(full) });
    }
  }
  walk(root, "");
  return files;
}

function summary(root: string, cfg: ProjectConfig, assets: Asset[]) {
  const counts = { audio: 0, video: 0, image: 0, text: 0 };
  let vectors = 0;
  for (const file of assets) for (const clip of file.slices) { counts[clip.track]++; vectors++; }
  return { root, config: cfg, files: assets.length, vectors, counts };
}

export function projectStatus(dir: string) {
  const root = projectRoot(dir), cfg = loadProject(root);
  const old = openSnapshot(root, cfg);
  try {
    return { ...summary(root, cfg, old?.assets || []), indexed: !!old, fingerprint: old?.fingerprint ?? null,
      bytes: old?.bytes ?? 0, checksum: old?.digest ?? null,
      staleFiles: old?.assets.filter(a => !currentAsset(root, a)).length ?? 0 };
  } finally { old?.close(); }
}
async function connect(cfg: ProjectConfig, old: Snapshot | undefined, options: Request, scope: ProjectScope) {
  const client = options.encoder ?? loopbackEncoder();
  const { model, fingerprint, dimensions } = await client.info(scope);
  const dimension = cfg.dimension;
  if (model !== cfg.model || !dimensions.includes(dimension) || (old && old.space !== spaceOf(cfg, fingerprint))) {
    throw new Error("Worker model, dimension or fingerprint differs from the project. Do not mix embedding spaces.");
  }
  return { client, identity: { model, dimension, fingerprint } };
}

export async function analyzeProject(dir: string, options: Request & { progress?: (path: string, encoded: number) => void } = {}) {
  const start = performance.now();
  return withScan(options, async scope => {
    const root = projectRoot(dir), cfg = loadProject(root);
    const lock = path.join(root, SNAPSHOT + ".lock");
    fs.writeFileSync(lock, JSON.stringify({ pid: process.pid, request: scope.requestID }), { flag: "wx", mode: 0o600 });
    let old: Snapshot | undefined;
    let writer: ReturnType<typeof snapshotWriter> | undefined;
    try {
      old = openSnapshot(root, cfg);
      const files = discover(root, cfg, scope);
      const byPath = new Map(old?.assets.map(a => [a.path, a]));
      const same = (file: Pick<Asset, "stamp" | "path">) => byPath.get(file.path)?.stamp === file.stamp;
      if (old && files.length === old.assets.length && files.every(same)) {
        return { ...summary(root, cfg, old.assets), reusedFiles: files.length, encoded: 0, written: false, elapsedMs: Math.round(performance.now() - start) };
      }
      const { client, identity } = await connect(cfg, old, options, scope);
      const assets: Asset[] = [];
      let reusedFiles = 0, encoded = 0;
      void scope.remainingMS;
      writer = snapshotWriter(root, cfg, identity.fingerprint);
      for (const file of files) {
        void scope.remainingMS;
        if (!currentAsset(root, file)) throw new Error("Asset moved or changed: " + file.path);
        if (old && same(file)) {
          const original = byPath.get(file.path)!;
          const offset = old.offsets.get(file.path)!;
          for (let i = 0; i < original.slices.length; i++) {
            void scope.remainingMS;
            writer.add(old.vector(offset + i));
          }
          assets.push(original);
          reusedFiles++;
          continue;
        }
        const asset: Asset = { ...file, slices: [] };
        try {
          for await (const { meta, input } of mediaSlices(path.join(root, file.path), cfg, scope)) {
            const vector = await client.encode(input, identity, scope);
            void scope.remainingMS;
            writer.add(Buffer.from(vector, "base64"));
            asset.slices.push(meta);
            encoded++;
            options.progress?.(file.path, encoded);
          }
        } catch (error) {
          void scope.remainingMS;
          throw new Error(file.path + ": " + (error instanceof Error ? error.message : String(error)));
        }
        assets.push(asset);
      }
      if (JSON.stringify(cfg) !== JSON.stringify(loadProject(root)) || assets.some(a => !currentAsset(root, a))) {
        throw new Error("Project changed during analysis. Run analyze again.");
      }
      old?.close(); old = undefined;
      void scope.remainingMS;
      writer.commit(assets, () => { void scope.remainingMS; });
      return { ...summary(root, cfg, assets), reusedFiles, encoded, written: true, elapsedMs: Math.round(performance.now() - start) };
    } finally {
      try { old?.close(); writer?.dispose(); } finally { fs.unlinkSync(lock); }
    }
  });
}

function cosine(a: number[], b: number[]) {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i]!, y = b[i]!;
    ab += x * y; aa += x * x; bb += y * y;
  }
  return ab / Math.sqrt(aa * bb);
}

export type ProjectQuery = { text: string } | { file: string };
export async function searchProject(dir: string, query: ProjectQuery, options: Request & { limit?: number; track?: Track } = {}) {
  const limit = options.limit ?? 5;
  if (!Number.isInteger(limit) || limit < 1 || limit > 100 || (options.track !== undefined && !tracks.includes(options.track))) {
    throw new Error("Invalid limit (1–100) or track");
  }
  const start = performance.now();
  return withOperation(options, async scope => {
    const root = projectRoot(dir), cfg = loadProject(root);
    const index = openSnapshot(root, cfg);
    if (!index) throw new Error("Run indexed project analyze first");
    try {
      const { client, identity } = await connect(cfg, index, options, scope);
      const inputs = [];
      if ("text" in query) {
        if (!query.text.trim() || query.text.length > 8192) throw new Error("Expected a short text query");
        inputs.push({ type: "text" as const, data: query.text });
      } else {
        const source = path.resolve(query.file);
        const kind = fileKind(source);
        if (!fs.lstatSync(source).isFile() || !kind || kind === "text") throw new Error("Expected an audio, image or video query");
        for await (const clip of mediaSlices(source, { ...cfg, tracks: [kind], clipSeconds: 60, strideSeconds: 60 }, scope)) {
          if (inputs.length) throw new Error("Use a query clip of at most 60 seconds");
          inputs.push(clip.input);
        }
      }
      if (!inputs[0]) throw new Error("No query media");
      const encoded = await client.encode(inputs[0], identity, scope);
      const vector = values(Buffer.from(encoded, "base64"), cfg.dimension);
      const encodedMs = Math.round(performance.now() - start);
      const rows = index.assets.filter(a => currentAsset(root, a));
      const ranked = await rank(rows, index, vector, limit, options.track, scope);
      return { root, model: cfg.model, dimension: cfg.dimension, queryType: inputs[0].type,
        hiddenStaleFiles: index.assets.length - rows.length, ...ranked,
        encodedMs, elapsedMs: Math.round(performance.now() - start) };
    } finally { index.close(); }
  });
}

/** Only a trusted caller can supply a private cache for the lifetime of a worker.
 * The portable file remains the sole durable store. A busy reader gets a private
 * scratch collection instead of opening another process's live native handle. */
async function rank(assets: Asset[], snapshot: Snapshot, vector: number[], limit: number, track: Track | undefined, scope: ProjectScope) {
  const session = process.env.INDEXED_PROJECT_SESSION_CACHE;
  const parent = session || process.env.INDEXED_PROJECT_CACHE || os.tmpdir();
  void scope.remainingMS;
  fs.mkdirSync(parent, { recursive: true, mode: 0o700 });
  const key = createHash("sha256").update(JSON.stringify(["zvec-v2", snapshot.digest, assets.map(a => a.path)])).digest("hex");
  const stable = path.join(parent, "project-" + key);
  const lock = stable + ".lock";
  let owned = false;
  if (session) {
    try { fs.mkdirSync(lock, { mode: 0o700 }); owned = true; }
    catch (e) { if ((e as NodeJS.ErrnoException).code !== "EEXIST") throw e; }
  }
  let scratch: string | undefined;
  try {
    const reuse = owned && fs.existsSync(path.join(stable, ".complete"));
    const localStorePath = reuse ? stable : (scratch = fs.mkdtempSync(path.join(parent, "indexed-query-")));
    const config = { localStorePath, embeddingSpace: snapshot.space };
    const collection = "project";
    const results = await withLocalVectorSession(config, async () => {
      const refs = new Map<string, { file: Asset; position: number; i: number }>();
      const batch: VectorRecord[] = [];
      async function insert() {
        void scope.remainingMS;
        await putLocalVectors(collection, batch.splice(0), config);
      }
      for (const file of assets) {
        const offset = snapshot.offsets.get(file.path)!;
        for (const [i, clip] of file.slices.entries()) {
          const position = offset + i;
          const id = "r" + position;
          refs.set(id, { file, position, i });
          if (reuse) continue;
          batch.push({ key: id, metadata: { embedding_space: snapshot.space, modality: clip.track },
            data: { float32: values(snapshot.vector(position), vector.length) } });
          if (batch.length === 64) await insert();
        }
      }
      if (batch.length) await insert();
      if (!refs.size) return [];
      void scope.remainingMS;
      const { vectors } = await queryLocalVectors(collection, vector, config, {
        limit, ...(track ? { filter: { modality: { $eq: track } } } : {}),
      });
      return vectors.map(v => {
        const record = refs.get(v.key);
        if (!record) throw new Error("Mismatched project cache");
        const { file, position, i } = record;
        return { path: file.path, ...file.slices[i]!, cosine: cosine(vector, values(snapshot.vector(position), vector.length)) };
      }).sort((a, b) => b.cosine - a.cosine);
    });
    if (owned && scratch && !fs.existsSync(stable)) {
      void scope.remainingMS;
      fs.writeFileSync(path.join(scratch, ".complete"), key, { flag: "wx", mode: 0o600 });
      fs.renameSync(scratch, stable);
      scratch = undefined;
    }
    return { results, reusedSearchCache: reuse };
  } finally {
    if (scratch) fs.rmSync(scratch, { recursive: true, force: true });
    if (owned) fs.rmdirSync(lock);
  }
}
