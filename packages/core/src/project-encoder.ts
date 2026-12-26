import type { ProjectScope } from "./project-scope.js";
export const OMNI = "WeMM-Embedding-Omni-9B";
export const DIMENSIONS = [64, 128, 256, 512, 1024, 2048, 4096] as const;
export type MediaInput = { type: "text" | "image" | "audio"; data: string }
  | { type: "video"; data: string[]; seconds: number };
export type Track = MediaInput["type"];
export interface ModelInfo {
  model: string;
  fingerprint: string;
  dimensions: number[];
}
export interface ProjectEncoder {
  info(scope: ProjectScope): Promise<ModelInfo>;
  encode(input: MediaInput, space: { model: string; fingerprint: string; dimension: number }, scope: ProjectScope): Promise<string>;
}

/** Authorization and transport always come from the trusted environment, never from the media folder. */
export function loopbackEncoder(): ProjectEncoder {
  const port = Number(process.env.INDEXED_WEMM_PORT);
  const key = process.env.INDEXED_WEMM_TOKEN || "";
  if (!Number.isInteger(port) || port < 1024 || port > 65535 || !/^[A-Za-z0-9_-]{32,128}$/.test(key)) {
    throw new Error("Start the WeMM worker and set INDEXED_WEMM_PORT and INDEXED_WEMM_TOKEN in the calling environment.");
  }
  async function request(route: string, scope: ProjectScope, body?: object) {
    const timeoutMs = scope.remainingMS;
    const data = body ? JSON.stringify({ ...body, operationId: scope.requestID, timeoutMs }) : "";
    if (Buffer.byteLength(data) > 12 * 1024 * 1024) throw new Error("WeMM media payload exceeds 12 MiB");
    const res = await fetch("http://127.0.0.1:" + port + "/v1/" + route, {
      method: body ? "POST" : "GET", redirect: "error", signal: AbortSignal.any([scope.signal, AbortSignal.timeout(timeoutMs)]),
      headers: { authorization: "Bearer " + key, "content-type": "application/json", "x-request-id": scope.requestID },
      ...(body ? { body: data } : {}),
    });
    if (!res.ok || !res.body) {
      await res.body?.cancel();
      throw new Error("WeMM " + route + " HTTP " + res.status);
    }
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let size = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      if ((size += value.byteLength) > 65536) {
        await reader.cancel();
        throw new Error("Oversized WeMM response");
      }
      chunks.push(value);
    }
    return JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
  }
  return {
    async info(scope) {
      const { model, fingerprint, dimensions } = await request("info", scope);
      if (model !== OMNI || typeof fingerprint !== "string" || !/^[a-f0-9]{64}$/.test(fingerprint)
          || !Array.isArray(dimensions) || !dimensions.every(Number.isSafeInteger)) {
        throw new Error("Incompatible WeMM worker identity");
      }
      return { model, fingerprint, dimensions };
    },
    async encode(input, { model, fingerprint, dimension }, scope) {
      const out = await request("embed", scope, { model, fingerprint, dimension, input });
      if (out.model !== model || out.fingerprint !== fingerprint || out.dimension !== dimension
          || out.operationId !== scope.requestID || typeof out.vector !== "string") {
        throw new Error("WeMM response changed model, dimension, operation or fingerprint");
      }
      return out.vector;
    },
  };
}
