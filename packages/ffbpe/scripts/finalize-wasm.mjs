import { copyFile, rm } from "node:fs/promises"

await rm(new URL("../wasm/.gitignore", import.meta.url), { force: true })

// Ship the original MIT notices alongside the compiled PAT code.
for (const file of ["LICENSE-GIGATOKEN", "LICENSE-CTOK"]) {
  await copyFile(
    new URL(`../../../crates/ffbpe-pat/${file}`, import.meta.url),
    new URL(`../wasm/${file}`, import.meta.url),
  )
}
