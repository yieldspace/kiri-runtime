// Build the browser package without bundling modules or changing asset URLs.
import { copyFile, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { parse } from "acorn";
import { minify } from "terser";

const root = join(import.meta.dirname, "..");
const stage = join(root, "dist/package");

// Preserve line numbers for shader diagnostics and the runtime's // # directives.
// Keep adjacent operators separate so ">" and "=" cannot become ">=".
function compactShader(text) {
  let depth = 0;
  const lines = text.split("\n").map(line => {
    if (!depth && line.trimStart().startsWith("// #")) return line.trim();
    let code = "";
    for (const part of line.split(/(\/\/|\/\*|\*\/)/)) {
      if (part === "/*") {
        depth++;
        code += " ";
      } else if (depth) {
        if (part === "*/") depth--;
      } else if (part === "//") break;
      else code += part;
    }
    return code.replace(/[ \t]+/g, " ")
      .replace(/ ?([(){}[\],;:]) ?/g, "$1")
      .replace(/(?<=\w) (?=[=+*\/%<>&|^-])|(?<=[=+*\/%<>&|^-]) (?=\w)/g, "");
  });
  return lines.join("\n").replace(/ (?=\n)|(?<=\n) /g, "");
}

// Edit only marked template spans, leaving JavaScript interpolations intact.
function compactTemplates(source) {
  if (!source.includes("wgsl")) return source;
  const marked = new Set();
  const tree = parse(source, {
    ecmaVersion: "latest", sourceType: "module",
    onComment(block, text, start, end) {
      if (block && text.trim() === "wgsl") marked.add(end + source.slice(end).search(/\S/));
    },
  });
  if (!marked.size) return source;

  const spans = [];
  function collect(node) {
    if (!node || typeof node !== "object") return;
    if (node.type === "TemplateLiteral" && marked.has(node.start)) spans.push(...node.quasis);
    Object.values(node).forEach(collect);
  }
  collect(tree);

  let result = "", offset = 0;
  for (const { start, end } of spans.sort((a, b) => a.start - b.start)) {
    result += source.slice(offset, start) + compactShader(source.slice(start, end));
    offset = end;
  }
  return result + source.slice(offset);
}

await rm(stage, { recursive: true, force: true });
await mkdir(join(stage, "src"), { recursive: true });
await mkdir(join(stage, "dist"));
for (const file of ["LICENSE", "README.md", "dist/kiri_runtime.wasm"]) {
  await copyFile(join(root, file), join(stage, file));
}

for (const file of await readdir(join(root, "src"))) {
  const input = join(root, "src", file);
  const output = join(stage, "src", file);
  if (file.endsWith(".d.ts")) {
    await copyFile(input, output);
  } else if (file === "kernels.wgsl") {
    await writeFile(output, compactShader(await readFile(input, "utf8")));
  } else if (file.endsWith(".mjs")) {
    const source = compactTemplates(await readFile(input, "utf8"));
    const { code } = await minify(source, {
      module: true,
      ecma: 2022,
      compress: { passes: 2 },
    });
    await writeFile(output, code + "\n");
  }
}

// Leave the staging directory packable only after every asset was generated.
const { devDependencies, scripts, ...pkg } = JSON.parse(await readFile(join(root, "package.json"), "utf8"));
await writeFile(join(stage, "package.json"), JSON.stringify(pkg, null, 2) + "\n");
