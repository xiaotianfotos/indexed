import fs from "node:fs";
import path from "node:path";
import { createHash, randomUUID } from "node:crypto";
import type { Slice, Slicing } from "./project-media.js";
import { DIMENSIONS, OMNI, type Track } from "./project-encoder.js";

export const SETTINGS = "indexed.project.json";
export const SNAPSHOT = ".indexed.vectors";
const MAGIC = Buffer.from("Indexed/Omni/1\n");
const PIPELINE = "pcm16-16k-mono/image896-jpeg3/video448-jpeg3-fps/text1024-v1";
const MAX_META = 96 * 1024 * 1024;
export interface ProjectConfig extends Slicing {
  version: 1;
  model: string;
  dimension: number;
}
export interface Asset { path: string; stamp: string; slices: Slice[] }
interface Manifest { space: string; fingerprint: string; assets: Asset[] }
export const tracks: Track[] = ["image", "video", "audio", "text"];

export function projectRoot(dir: string) {
  let root = fs.realpathSync(dir);
  for (;;) {
    if (fs.existsSync(path.join(root, SETTINGS))) return root;
    const parent = path.dirname(root);
    if (root === parent) throw new Error("No " + SETTINGS + " above this folder. Run indexed project init at the intended root.");
    root = parent;
  }
}
export function initProject(dir: string, dimension = 4096) {
  const root = fs.realpathSync(dir);
  if (!fs.statSync(root).isDirectory() || fs.existsSync(path.join(root, SNAPSHOT))) throw new Error("Expected a folder without an existing index");
  const config = validateConfig({ version: 1, model: OMNI, dimension, clipSeconds: 14, strideSeconds: 10, frames: 4,
    tracks: ["image", "video", "audio"] });
  fs.writeFileSync(path.join(root, SETTINGS), JSON.stringify(config, null, 2) + "\n", { flag: "wx", mode: 0o600 });
  return { root, config };
}

function validateConfig(c: ProjectConfig): ProjectConfig {
  if (!c || c.version !== 1 || c.model !== OMNI || !DIMENSIONS.some(d => d === c.dimension)
      || !Number.isInteger(c.clipSeconds) || c.clipSeconds < 1 || c.clipSeconds > 60
      || !Number.isInteger(c.strideSeconds) || c.strideSeconds < 1 || c.strideSeconds > c.clipSeconds
      || !Number.isInteger(c.frames) || c.frames < 2 || c.frames > 12
      || !Array.isArray(c.tracks) || !c.tracks.length || new Set(c.tracks).size !== c.tracks.length
      || !c.tracks.every(t => tracks.includes(t))) throw new Error("Invalid WeMM project settings or unsupported dimension");
  const { version, model, dimension, clipSeconds, strideSeconds, frames } = c;
  const result = { version, model, dimension, clipSeconds, strideSeconds, frames, tracks: [...c.tracks].sort() };
  if (Object.keys(c).some(k => !Object.hasOwn(result, k))) throw new Error("Unknown project setting");
  return result;
}
export function loadProject(root: string): ProjectConfig {
  const file = path.join(root, SETTINGS);
  const stat = fs.lstatSync(file);
  if (!stat.isFile() || stat.size > 16384) throw new Error("Invalid project configuration file");
  return validateConfig(JSON.parse(fs.readFileSync(file, "utf8")));
}
export function spaceOf(cfg: ProjectConfig, fingerprint: string) {
  if (!/^[0-9a-f]{64}$/.test(fingerprint)) throw new Error("Invalid model fingerprint");
  return "project:v1:" + createHash("sha256").update(JSON.stringify([PIPELINE, validateConfig(cfg), fingerprint])).digest("hex");
}
export function stamp(file: string) {
  const stat = fs.lstatSync(file, { bigint: true });
  if (!stat.isFile()) throw new Error("Expected regular file");
  return stat.size + ":" + stat.mtimeNs;
}
export function validRelative(file: string) {
  return typeof file === "string" && file.length > 0 && !path.isAbsolute(file) && !/[\\:\0]/.test(file)
    && file.split("/").every(s => !!s && !s.startsWith("."));
}
export function currentAsset(root: string, asset: Pick<Asset, "path" | "stamp">) {
  if (!validRelative(asset.path)) return false;
  const full = path.resolve(root, asset.path);
  try {
    if (fs.realpathSync(full) !== full || stamp(full) !== asset.stamp) return false;
    for (let at = path.dirname(full); at !== root; at = path.dirname(at)) {
      if (path.dirname(at) === at || fs.existsSync(path.join(at, SETTINGS))) return false;
    }
    return true;
  } catch { return false; }
}
export function verifyVector(data: Buffer, dim: number) {
  if (data.length !== dim * 4) throw new Error("Embedding dimension mismatch");
  let norm = 0;
  for (let i = 0; i < dim; i++) norm += data.readFloatLE(i * 4) ** 2;
  if (!Number.isFinite(norm) || norm <= 0) throw new Error("Invalid embedding vector");
  return data;
}
export function values(data: Buffer, dim: number) {
  verifyVector(data, dim);
  return Array.from({ length: dim }, (_, i) => data.readFloatLE(i * 4));
}
function readAt(fd: number, n: number, offset: number) {
  const data = Buffer.alloc(n);
  if (fs.readSync(fd, data, 0, n, offset) !== n) throw new Error("Truncated project index");
  return data;
}

/** Portable zvec input snapshot. The project never needs native collection files, absolute paths, clips or secrets. */
export function openSnapshot(root: string, cfg: ProjectConfig) {
  return readSnapshot(path.join(root, SNAPSHOT), cfg);
}
function readSnapshot(file: string, cfg: ProjectConfig) {
  if (!fs.existsSync(file)) return undefined;
  const s = fs.lstatSync(file);
  if (!s.isFile() || s.size < MAGIC.length + 36) throw new Error("Not an Indexed project file");
  const fd = fs.openSync(file, "r");
  try {
    const len = readAt(fd, 4, s.size - 36).readUInt32LE();
    const end = s.size - 36 - len;
    if (len > MAX_META || end < MAGIC.length || !readAt(fd, MAGIC.length, 0).equals(MAGIC)) throw new Error("Invalid project index format");
    const manifest: Manifest = JSON.parse(readAt(fd, len, end).toString("utf8"));
    if (manifest.space !== spaceOf(cfg, manifest.fingerprint)) {
      throw new Error("Project settings differ from the index. Restore the original settings or move the old index aside and analyze again.");
    }
    const offsets = new Map<string, number>();
    let count = 0;
    if (!Array.isArray(manifest.assets)) throw new Error("Invalid asset list");
    for (const a of manifest.assets) {
      if (!validRelative(a.path) || offsets.has(a.path) || typeof a.stamp !== "string" || !Array.isArray(a.slices)) throw new Error("Invalid asset record");
      offsets.set(a.path, count);
      for (const clip of a.slices) {
        if (!cfg.tracks.includes(clip.track) || !((clip.start === null && clip.end === null)
            || (Number.isFinite(clip.start) && Number.isFinite(clip.end) && clip.start! >= 0 && clip.end! > clip.start!))) {
          throw new Error("Invalid slice");
        }
        count++;
      }
    }
    if (MAGIC.length + count * cfg.dimension * 4 !== end) throw new Error("Project vector count mismatch");
    const hash = createHash("sha256");
    for (let pos = 0; pos < s.size - 32; pos += 1024 * 1024) hash.update(readAt(fd, Math.min(1024 * 1024, s.size - 32 - pos), pos));
    const digest = hash.digest();
    if (!digest.equals(readAt(fd, 32, s.size - 32))) throw new Error("Project index checksum mismatch");
    return { ...manifest, offsets, count, digest: digest.toString("hex"), bytes: s.size,
      vector(i: number) {
        if (!Number.isInteger(i) || i < 0 || i >= count) throw new Error("Invalid vector offset");
        return readAt(fd, cfg.dimension * 4, MAGIC.length + i * cfg.dimension * 4);
      },
      close() { fs.closeSync(fd); },
    };
  } catch (error) { fs.closeSync(fd); throw error; }
}

export function snapshotWriter(root: string, cfg: ProjectConfig, fingerprint: string) {
  const file = path.join(root, SNAPSHOT);
  const temp = file + "." + randomUUID() + ".tmp";
  const hash = createHash("sha256");
  let fd = fs.openSync(temp, "wx", 0o600);
  let committed = false;
  let rows = 0;
  function append(data: Buffer) {
    if (fs.writeSync(fd, data) !== data.length) throw new Error("Incomplete project write");
    hash.update(data);
  }
  return {
    add(data: Buffer) {
      if (!rows) append(MAGIC);
      append(verifyVector(data, cfg.dimension));
      rows++;
    },
    commit(assets: Asset[], beforePublish: () => void) {
      if (!rows) append(MAGIC);
      if (assets.reduce((n, a) => n + a.slices.length, 0) !== rows) throw new Error("Missing project vectors");
      const meta = Buffer.from(JSON.stringify({ space: spaceOf(cfg, fingerprint), fingerprint, assets } satisfies Manifest));
      if (meta.length > MAX_META) throw new Error("Project metadata exceeds limit");
      append(meta);
      const len = Buffer.alloc(4);
      len.writeUInt32LE(meta.length);
      append(len);
      if (fs.writeSync(fd, hash.digest()) !== 32) throw new Error("Incomplete checksum");
      fs.fsyncSync(fd);
      fs.closeSync(fd);
      fd = -1;
      const checked = readSnapshot(temp, cfg);
      if (!checked) throw new Error("Snapshot disappeared before publication");
      checked.close();
      beforePublish();
      fs.renameSync(temp, file);
      committed = true;
    },
    dispose() {
      if (fd !== -1) fs.closeSync(fd);
      if (!committed) fs.rmSync(temp, { force: true });
    },
  };
}
