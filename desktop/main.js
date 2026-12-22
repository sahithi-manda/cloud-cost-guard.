const path = require("path");
const { spawn } = require("child_process");
const { app, BrowserWindow, Menu, shell } = require("electron");
const {
  findAvailablePort,
  resolveAppPaths,
  terminateChildProcess,
  waitForHealthUrl,
} = require("./runtime");

let mainWindow = null;
let mlProcess = null;
let backendProcess = null;
let activeBackendPort = 8000;
let activeMlPort = 8001;

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });
}

function buildAppMenu() {
  const template = [
    {
      label: "Cloud Cost Guard",
      submenu: [
        {
          label: "Dashboard",
          click: () => mainWindow && mainWindow.loadURL(`http://127.0.0.1:${activeBackendPort}/`),
        },
        {
          label: "Open ML Engine API Docs",
          click: () => shell.openExternal(`http://127.0.0.1:${activeMlPort}/docs`),
        },
        {
          label: "Open Backend API Docs",
          click: () => shell.openExternal(`http://127.0.0.1:${activeBackendPort}/docs`),
        },
        { type: "separator" },
        { role: "reload" },
        { role: "toggleDevTools" },
        { type: "separator" },
        { role: "quit" },
      ],
    },
    { role: "editMenu" },
    { role: "viewMenu" },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function spawnUvicornService({ pythonExe, cwd, appTarget, port, extraEnv }) {
  const logs = [];
  const child = spawn(
    pythonExe,
    ["-m", "uvicorn", appTarget, "--host", "127.0.0.1", "--port", String(port)],
    {
      cwd,
      env: { ...process.env, ...extraEnv },
      windowsHide: true,
    }
  );
  child.stderr.on("data", (chunk) => {
    logs.push(chunk.toString());
    if (logs.length > 40) logs.shift();
  });
  return { child, getLogs: () => logs.join("") };
}

async function startDesktopApp() {
  mainWindow = new BrowserWindow({
    width: 1340,
    height: 860,
    minWidth: 960,
    minHeight: 680,
    backgroundColor: "#0f172a",
    title: "Cloud Cost Guard",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: "deny" };
  });

  await mainWindow.loadFile(path.join(__dirname, "loading.html"));

  const paths = resolveAppPaths({
    isPackaged: app.isPackaged,
    desktopDir: __dirname,
    resourcesPath: process.resourcesPath,
  });

  activeMlPort = await findAvailablePort(8001);
  activeBackendPort = await findAvailablePort(8000);
  if (activeBackendPort === activeMlPort) {
    activeBackendPort = await findAvailablePort(activeMlPort + 1);
  }

  const dbPath = path.join(app.getPath("userData"), "cloud_cost_guard.db");

  const mlRunner = spawnUvicornService({
    pythonExe: paths.pythonExe,
    cwd: paths.repoRoot,
    appTarget: "cloud_cost_guard.api.main:app",
    port: activeMlPort,
    extraEnv: { PYTHONPATH: paths.mlPythonPath },
  });
  mlProcess = mlRunner.child;

  const backendRunner = spawnUvicornService({
    pythonExe: paths.pythonExe,
    cwd: paths.repoRoot,
    appTarget: "backend.main:app",
    port: activeBackendPort,
    extraEnv: {
      PYTHONPATH: paths.backendPythonPath,
      ML_SERVICE_URL: `http://127.0.0.1:${activeMlPort}`,
      DATABASE_URL: `sqlite:///${dbPath}`,
      CLOUD_COST_GUARD_FRONTEND_DIST: paths.frontendDist,
    },
  });
  backendProcess = backendRunner.child;

  try {
    await waitForHealthUrl(`http://127.0.0.1:${activeMlPort}/ml/health`, 45000);
    await waitForHealthUrl(`http://127.0.0.1:${activeBackendPort}/health`, 45000);
    buildAppMenu();
    await mainWindow.loadURL(`http://127.0.0.1:${activeBackendPort}/`);
  } catch (err) {
    const details = `${err.message}\n\n${mlRunner.getLogs()}\n${backendRunner.getLogs()}`.slice(
      0,
      1500
    );
    await mainWindow.webContents.executeJavaScript(`
      document.getElementById('spinner').style.display = 'none';
      document.getElementById('title').textContent = 'Startup Failed';
      document.getElementById('status').textContent = 'Verify Python virtual environment dependencies and restart.';
      const box = document.getElementById('error-box');
      box.style.display = 'block';
      box.textContent = ${JSON.stringify(details)};
    `);
  }
}

app.whenReady().then(startDesktopApp);

app.on("before-quit", () => {
  terminateChildProcess(backendProcess);
  terminateChildProcess(mlProcess);
});

app.on("window-all-closed", () => {
  app.quit();
});
