import assert from "node:assert/strict";
import http from "node:http";
import net from "node:net";
import path from "node:path";
import test from "node:test";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { findAvailablePort, resolveAppPaths, waitForHealthUrl } = require("../runtime.js");

test("resolveAppPaths locates repo root, dist, and virtualenv Python in dev mode", () => {
  const desktopDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const paths = resolveAppPaths({
    isPackaged: false,
    desktopDir,
    resourcesPath: "",
    env: {},
  });
  assert.ok(paths.repoRoot.endsWith("cloud-cost-guard"));
  assert.ok(paths.frontendDist.endsWith(path.join("frontend", "dist")));
  assert.ok(paths.pythonExe.toLowerCase().includes("python"));

  const packagedPortable = resolveAppPaths({
    isPackaged: true,
    desktopDir: "C:\\Windows\\Temp\\app.asar",
    resourcesPath: "C:\\Windows\\Temp\\resources",
    env: { PORTABLE_EXECUTABLE_DIR: path.join(desktopDir, "dist") },
    execPath: "C:\\Windows\\Temp\\Cloud Cost Guard.exe",
    cwd: "C:\\Windows\\System32",
  });
  assert.ok(packagedPortable.pythonExe.includes(".venv"));
});

test("findAvailablePort falls back cleanly when preferred port is occupied", async () => {
  const blocker = net.createServer();
  await new Promise((resolve) => blocker.listen(0, "127.0.0.1", resolve));
  const occupiedPort = blocker.address().port;

  try {
    const allocated = await findAvailablePort(occupiedPort);
    assert.notEqual(allocated, occupiedPort);
    assert.ok(allocated > 0);
  } finally {
    await new Promise((resolve) => blocker.close(resolve));
  }
});

test("waitForHealthUrl succeeds once local HTTP endpoint returns 200", async () => {
  let hits = 0;
  const server = http.createServer((req, res) => {
    hits += 1;
    if (hits < 2) {
      res.writeHead(503);
      res.end("starting");
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: "ok" }));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;

  try {
    const ok = await waitForHealthUrl(`http://127.0.0.1:${port}/health`, 5000, 50);
    assert.equal(ok, true);
    assert.ok(hits >= 2);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});
