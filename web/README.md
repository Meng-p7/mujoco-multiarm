# 机械臂交互展厅

[在线试玩](https://meng-p7.github.io/mujoco-multiarm/) · 选择场景后点 **运行专家**。拖动旋转、滚轮或双指缩放；点击桌面（或点 **随机摆放**）在机械臂可达的范围内重新摆放任务物体，插销场景摆放的是销杆。重新摆放或重置会中断当前演示。青绿色是放置目标，琥珀色是双臂共享区。

## 本地运行

构建需要项目默认 Pixi 环境和 Node.js 22.12+（或 20.19+）；浏览器只需 WebGL 2 和 WebAssembly。以下命令从**仓库根目录**运行：

```bash
npm --prefix web ci
npm --prefix web run dev      # 自动导出场景，然后启动 Vite
# 或构建真实的静态站点并检查子路径：
npm --prefix web run build
npm --prefix web run preview -- --base=/mujoco-multiarm/
```

`web/dist/` 可交给任意静态 HTTP 服务。不要用 `file://` 打开。`npm run dev` 和 `npm run build` 会调用以下导出命令；也可以单独导出到新目录：

```bash
pixi run python scripts/export_web_scenes.py --output outputs/web-scenes
```

- 导出器通过 `make_env` 使用和 Python 演示相同的 `SceneBuilder`。四份 MJCF 共享 `meshes/`，包括运行时调整过的夹爪参数、起始关键帧和指尖控制点。仅显示用的网格简化为二进制 MSH；参与碰撞的网格不简化。原始模型许可随产物分发。`web/public/scenes/` 和 `web/dist/` 都是生成目录，不提交。
- 使用 [mujoco_wasm](https://github.com/zalo/mujoco_wasm) 采用的官方单线程 JS 绑定 `@mujoco/mujoco`，在浏览器虚拟文件系统编译 MJCF。无 Python 服务、外部 CDN、视频或预生成动作序列。物理步长来自模型（2 ms），每 10 步根据当前状态执行一次指尖雅可比 IK，Three.js 按 `requestAnimationFrame` 独立渲染。目标 60 FPS，面板显示实测值；性能取决于设备和硬件加速。
- Vite 使用相对 base，WASM 由 `?url` 打包并通过 `locateFile` 加载；无需 `SharedArrayBuffer` 或特殊隔离响应头。

## 浏览器验收与部署

先构建，再从 `web/` 运行 `npx playwright install chromium` 和 `npm test`。测试会在 `/mujoco-multiarm/` 提供构建产物、启动无头 Chromium 并操作展厅。已有 Chromium 时可设置 `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH`。CI 使用软件 WebGL，不对托管机的帧率作保证；在启用图形加速的 Linux 上用 `SHOWROOM_GPU=1 npm test` 可额外验证 GPU 渲染器和 60 Hz 显示器上的实测帧率（中位数至少 57 FPS）。

仓库管理员首次在 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。此后推送 `main` 或手动运行 **Showroom Pages** 即可：工作流用锁定依赖导出、构建，浏览器验收通过后只发布 `web/dist/`。Fork 请将 README 的试玩链接改成自己的 Pages 地址。
