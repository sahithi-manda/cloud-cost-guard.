const fs = require("fs");
const http = require("http");
const net = require("net");
const path = require("path");
const { execFileSync } = require("child_process");

function _findVenvPython(startDirs) {
  const visited = new Set();
  for (const startDir of startDirs.filter(Boolean)) {
    let current = path.resolve(startDir);
    for (let depth = 0; depth < 5; depth += 1) {
      if (!visited.has(current)) {
        visited.add(current);
        const winVenv = path.join(current, ".venv", "Scripts", "python.exe");
        const posixVenv = path.join(current, ".venv", "bin", "python");
        if (fs.existsSync(winVenv)) return winVenv;
        if (fs.existsSync(posixVenv)) return posixVenv;
      }
      const parent = path.dirname(current);
      if (parent === current) break;
      current = parent;
    }
  }
  return "python";
}

function resolveAppPaths({
  isPackaged,
  desktopDir,
  resourcesPath,
  env = process.env,
  execPath = process.execPath,
  cwd = process.cwd(),
}) {
  const repoRoot = isPackaged
    ? path.join(resourcesPath, "app_python")
    : path.resolve(desktopDir, "..");

  const frontendDist = isPackaged
    ? path.join(resourcesPath, "frontend", "dist")
    : path.join(repoRoot, "frontend", "dist");

  const envPython = env.CLOUD_COST_GUARD_PYTHON;
  const pythonExe =
    envPython && fs.existsSync(envPython)
      ? envPython
      : _findVenvPython([
          desktopDir,
          env.PORTABLE_EXECUTABLE_DIR,
          path.dirname(execPath),
          cwd,
        ]);

  return {
    repoRoot,
    frontendDist,
    pythonExe,
    mlPythonPath: path.join(repoRoot, "src"),
    backendPythonPath: `${path.join(repoRoot, "src")}${path.delimiter}${repoRoot}`,
  };
}

function tryListenPort(port) {
  return new Promise((resolve) => {
    const server = net.createServer();
    server.unref();
    server.once("error", () => resolve(null));
    server.listen({ port, host: "127.0.0.1" }, () => {
      const assigned = server.address().port;
      server.close(() => resolve(assigned));
    });
  });
}

async function findAvailablePort(preferredPort) {
  const firstTry = await tryListenPort(preferredPort);
  if (firstTry !== null) {
    return firstTry;
  }
  const ephemeral = await tryListenPort(0);
  if (ephemeral === null) {
    throw new Error(`Unable to allocate local TCP port near ${preferredPort}`);
  }
  return ephemeral;
}

function httpGetStatus(url) {
  return new Promise((resolve) => {
    const req = http.get(url, (res) => {
      res.resume();
      resolve(res.statusCode || 0);
    });
    req.on("error", () => resolve(0));
    req.setTimeout(1500, () => {
      req.destroy();
      resolve(0);
    });
  });
}

async function waitForHealthUrl(url, timeoutMs = 30000, pollIntervalMs = 300) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const status = await httpGetStatus(url);
    if (status >= 200 && status < 300) {
      return true;
    }
    await new Promise((r) => setTimeout(r, pollIntervalMs));
  }
  throw new Error(`Timed out waiting for service readiness at ${url}`);
}

function terminateChildProcess(child) {
  if (!child || child.killed || child.exitCode !== null) {
    return;
  }
  if (process.platform === "win32" && child.pid) {
    try {
      execFileSync("taskkill", ["/pid", String(child.pid), "/T", "/F"], { stdio: "ignore" });
      return;
    } catch {
      // Fallback below
    }
  }
  try {
    child.kill("SIGTERM");
  } catch {
    // Process already exited
  }
}

module.exports = {
  findAvailablePort,
  resolveAppPaths,
  terminateChildProcess,
  waitForHealthUrl,
};
