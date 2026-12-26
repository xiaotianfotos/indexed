import { parseArgs } from "node:util";
import { analyzeProject, initProject, projectStatus, searchProject } from "@indexed/core";

export const projectHelp = [
  "  indexed project init [--root DIR] [--dimension 4096]",
  "  indexed project status [--root DIR]",
  "  indexed project analyze [--root DIR]",
  "  indexed project search QUERY | --file MEDIA [--track audio|video|image|text] [--limit 5] [--root DIR]",
].join("\n");

export async function projectCommand(args: string[]) {
  const [action, ...rest] = args;
  if (!action || action === "help" || action === "--help") {
    process.stdout.write(projectHelp + "\n");
    return;
  }
  const { values, positionals } = parseArgs({
    args: rest, strict: true, allowPositionals: true,
    options: {
      root: { type: "string" }, dimension: { type: "string" }, file: { type: "string" },
      track: { type: "string" }, limit: { type: "string" },
    },
  });
  const root = values.root ?? process.cwd();
  if (action !== "search" && (positionals.length || values.file !== undefined || values.track !== undefined || values.limit !== undefined)
      || action !== "init" && values.dimension !== undefined) throw new Error(projectHelp);
  const print = (value: unknown) => process.stdout.write(JSON.stringify(value, null, 2) + "\n");
  if (action === "init") { print(initProject(root, Number(values.dimension ?? 4096))); return; }
  if (action === "status") { print(projectStatus(root)); return; }
  const controller = new AbortController();
  const cancel = () => controller.abort();
  process.once("SIGINT", cancel);
  process.once("SIGTERM", cancel);
  try {
    const signal = controller.signal;
    if (action === "analyze") {
      print(await analyzeProject(root, { signal, progress: (file, n) => {
        if (n === 1 || n % 10 === 0) process.stderr.write("Encoded " + n + " · " + JSON.stringify(file) + "\n");
      } }));
    } else if (action === "search") {
      const { file, track } = values;
      if ((file !== undefined) === !!positionals.length || (track !== undefined && track !== "audio" && track !== "image" && track !== "video" && track !== "text")) throw new Error(projectHelp);
      print(await searchProject(root, file !== undefined ? { file } : { text: positionals.join(" ") },
        { signal, limit: Number(values.limit ?? 5), ...(track ? { track } : {}) }));
    } else throw new Error(projectHelp);
  } finally {
    process.off("SIGINT", cancel);
    process.off("SIGTERM", cancel);
  }
}
