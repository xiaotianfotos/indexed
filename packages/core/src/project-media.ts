import type { ProjectScope } from "./project-scope.js";
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { throwIfAborted } from "@indexed/clients/operation";
import type { MediaInput, Track } from "./project-encoder.js";

export interface Slicing {
  clipSeconds: number;
  strideSeconds: number;
  frames: number;
  tracks: Track[];
}
export interface Slice {
  track: Track;
  start: number | null;
  end: number | null;
  part?: number;
}
const extensions: Record<Track, Set<string>> = {
  image: new Set([".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".heic"]),
  audio: new Set([".wav", ".ogg", ".opus", ".m4a", ".aif", ".aiff", ".aac", ".mp3", ".flac", ".wma"]),
  video: new Set([".mov", ".mp4", ".m4v", ".mkv", ".avi", ".webm", ".mxf", ".mts", ".m2ts", ".mpg", ".mpeg", ".flv"]),
  text: new Set([".txt", ".md", ".srt", ".vtt"]),
};
export function fileKind(file: string): Track | undefined {
  return (Object.keys(extensions) as Track[]).find(kind => extensions[kind].has(path.extname(file).toLowerCase()));
}

/** One bounded pipe per decode. Do not write clips next to source footage. */
function capture(bin: "ffmpeg" | "ffprobe", args: string[], scope: ProjectScope, cap: number) {
  void scope.remainingMS;
  return new Promise<Buffer>((resolve, reject) => {
    const child = spawn(bin, ["-v", "error", ...args], { stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
    const buffers: Buffer[] = [];
    let bytes = 0, message = "";
    let error: Error | undefined;
    const kill = () => { if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL"); };
    child.stdout.on("data", (chunk: Buffer) => {
      if ((bytes += chunk.length) > cap) { error = new Error("Decoded media exceeds project limits"); kill(); }
      else buffers.push(chunk);
    });
    child.stderr.setEncoding("utf8").on("data", (s: string) => { message = (message + s).slice(-512); });
    child.once("error", e => { error = e; });
    child.once("close", code => {
      scope.signal.removeEventListener("abort", kill);
      try {
        throwIfAborted(scope.signal);
        if (error) throw error;
        if (code !== 0) throw new Error(message || bin + " failed");
        resolve(Buffer.concat(buffers));
      } catch (e) { reject(e); }
    });
    scope.signal.addEventListener("abort", kill, { once: true });
    if (scope.signal.aborted) kill();
  });
}

// Do not allow network protocols or playlist/concat demuxers in an untrusted project.
const localInput = ["-protocol_whitelist", "file", "-format_whitelist",
  "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpegts,mpeg,mxf,avi,flv,asf,ogg,wav,mp3,aac,aiff,flac,image2,jpeg_pipe,png_pipe,tiff_pipe,bmp_pipe,webp_pipe"];
export function* windows(duration: number, cfg: Slicing) {
  if (!Number.isFinite(duration) || duration <= 0 || duration > 7 * 86400
      || !Number.isInteger(cfg.strideSeconds) || cfg.strideSeconds < 1 || cfg.clipSeconds < cfg.strideSeconds) {
    throw new Error("Invalid stream duration or project stride");
  }
  for (let start = 0; start < duration; start += cfg.strideSeconds) {
    yield { start, end: Math.min(start + cfg.clipSeconds, duration) };
  }
}

const imageArgs = (edge: number) => "scale=" + edge + ":" + edge + ":force_original_aspect_ratio=decrease:force_divisible_by=2";
const jpeg = ["-q:v", "3", "-c:v", "mjpeg", "-threads", "1", "-f", "image2pipe", "pipe:1"];
async function decode(file: string, options: string[], stream: string[], scope: ProjectScope) {
  return capture("ffmpeg", ["-nostdin", "-xerror", "-threads", "3", ...options, ...localInput, "-i", file, ...stream], scope, 12 * 1024 * 1024);
}

function splitFrames(raw: Buffer) {
  const images: string[] = [];
  let off = 0;
  while (off < raw.length) {
    const end = raw.indexOf(Buffer.from([255, 217]), off + 2);
    if (raw[off] !== 255 || raw[off + 1] !== 216 || end < 0) throw new Error("Invalid frame from FFmpeg");
    images.push(raw.subarray(off, end + 2).toString("base64"));
    off = end + 2;
  }
  if (images.length === 1) images.push(images[0]!);
  return images;
}

export async function* mediaSlices(file: string, cfg: Slicing, scope: ProjectScope):
  AsyncGenerator<{ meta: Slice; input: MediaInput }> {
  const kind = fileKind(file);
  if (!kind) throw new Error("Unsupported file");
  if (kind === "text") {
    if (!cfg.tracks.includes("text")) return;
    if (fs.statSync(file).size > 8 * 1024 * 1024) throw new Error("Text file exceeds 8 MiB");
    const text = new TextDecoder("utf-8", { fatal: true }).decode(fs.readFileSync(file));
    let part = 0;
    for (const [data] of text.matchAll(/[\s\S]{1,1024}/gu)) {
      part++;
      if (data.trim()) yield { meta: { track: kind, start: null, end: null, part }, input: { type: kind, data } };
    }
    return;
  }
  if (kind === "image") {
    if (!cfg.tracks.includes("image")) return;
    const raw = await decode(file, [], ["-map", "0:v:0", "-frames:v", "1", "-vf", imageArgs(896), ...jpeg], scope);
    if (!raw.length) throw new Error("Empty image");
    yield { meta: { track: kind, start: null, end: null }, input: { type: kind, data: raw.toString("base64") } };
    return;
  }
  const probe = await capture("ffprobe", [...localInput, "-show_entries",
    "stream=index,codec_type,duration:stream_disposition=attached_pic:format=duration", "-of", "json", "-i", file], scope, 128 * 1024);
  const info = JSON.parse(probe.toString("utf8")) as {
    streams: { index: number; codec_type: string; duration?: string; disposition?: { attached_pic?: number } }[];
    format: { duration?: string };
  };
  for (const track of ["audio", "video"] as const) {
    if (!cfg.tracks.includes(track) || (kind === "audio" && track === "video")) continue;
    const stream = info.streams.find(x => x.codec_type === track && !x.disposition?.attached_pic);
    if (!stream) continue;
    const duration = Number(stream.duration) || Number(info.format.duration);
    for (const { start, end } of windows(duration, cfg)) {
      const seconds = end - start;
      const params = ["-ss", String(start), "-t", String(seconds)];
      const map = ["-map", "0:" + stream.index];
      if (track === "audio") {
        const raw = await decode(file, params, [...map, "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"], scope);
        if (!raw.length) throw new Error("Empty audio slice at " + start);
        yield { meta: { track, start, end }, input: { type: track, data: raw.toString("base64") } };
      } else {
        const vf = "fps=" + (cfg.frames / seconds).toFixed(6) + ":start_time=0:round=up," + imageArgs(448);
        const raw = await decode(file, params, [...map, "-frames:v", String(cfg.frames), "-vf", vf, ...jpeg], scope);
        const data = splitFrames(raw);
        if (!data.length) throw new Error("Empty video slice at " + start);
        yield { meta: { track, start, end }, input: { type: track, data, seconds } };
      }
    }
  }
}
