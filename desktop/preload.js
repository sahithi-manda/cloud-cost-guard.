const { contextBridge } = require("electron");

contextBridge.exposeInMainWorld("cloudCostGuardDesktop", {
  isDesktop: true,
  platform: process.platform,
});
