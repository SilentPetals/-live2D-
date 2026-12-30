# Hakimi Live2D Studio

基于 AI 分层立绘与 WebGL2 的本地实时 Live2D 虚拟形象工作台，支持 100% 本地离线摄像头面捕。

---

## 使用说明

### 环境要求
- Python 3（已加入系统 `PATH`，仅使用标准库，运行舞台无需 `pip install`）
- 支持 WebGL2 的现代桌面浏览器（推荐 Chrome / Edge）

### 1. 下载离线面捕依赖（首次使用摄像头面捕时执行一次）
```bash
python live2d_hakimi/scripts/fetch_stage4_vendor.py
```
> 该脚本会下载官方 MediaPipe 模型与 1€ Filter 至 `live2d_hakimi/studio/vendor/` 并校验哈希，完成后即全程本地离线运行。如果只体验鼠标跟随、手势与自动演示，可跳过此步。

### 2. 启动
- **Windows 一键启动**：直接双击根目录下的 `start.bat`（后台无黑窗口静默运行，就绪后自动打开浏览器）。
- **命令行 / 跨平台启动**：
  ```bash
  python live2d_hakimi/launch_studio.py
  ```
  启动后访问：`http://localhost:8765/studio/`

### 3. 界面与交互
- **舞台操作**：直接拖拽角色手部抬臂（2-Bone IK）、滚轮缩放、双击复位；底部按钮可触发摸摸头、挥手、抖猫耳、摇尾巴、眨眼。
- **视图与背景**：顶部工具栏可切换「舞台预览 / 网格视图 / 纯线框」、「全身 / 半身 / 特写」及「星空 / 灰底 / 透明棋盘格 / 直播绿幕」。
- **摄像头面捕**：右侧切至「摄像头面捕」→ 点击「开启摄像头面捕」（无摄像头可点「模拟体验」）。
  - 戴眼镜用户可使用内置的 **睁眼 / 闭眼一键校准** 与 **Wink 辅助**，设置会自动保存在浏览器本地。
  - 可勾选隐藏左下角 `FACE WIREFRAME` 预览框。
  - 所有视频帧仅在浏览器本地 WASM/WebGL 处理，零云端上传。

### 4. 关闭
- **Windows 一键关闭**：关闭网页后，双击根目录下的 `shutdown.bat` 即可结束后台服务并释放 `8765` 端口。
- **命令行启动**：在终端按 `Ctrl + C` 停止。

---

## 项目简介

- **34 图层 WebGL2 2.5D 引擎**：纯原生 JS + WebGL2，支持头部/身体 2.5D 伪立体变形、头发/猫耳/尾巴/衣摆弹簧物理与自然呼吸眨眼。
- **双轨手部与平滑肩袖**：三段式手臂 + 贝塞尔肩部连续蒙皮，支持 10 套手势精灵切换及正反手独立五指绑定。
- **本地离线面捕**：基于 `@mediapipe/tasks-vision`（478 点人脸 + 52 ARKit Blendshapes，可选手部与上半身骨架融合）搭配 `1€ Filter` 低延迟防抖。

## 云端部署（Antigravity Apps / Cloud Run）

仓库根目录已内置精简的多阶段 `Dockerfile`（构建时自动执行 `fetch_stage4_vendor.py` 拉取离线模型，并剔除 `raw/` 与 `preview/`，以 Nginx 监听 `$PORT` 并自动将 `/` 重定向至 `/studio/`）。在 Antigravity **Remote** 会话中关联本仓库后，直接让智能体按 `Dockerfile` 部署到 **Antigravity Apps (Cloud Run)** 即可获得带 HTTPS 的公网访问地址。

## 目录结构

```text
.
├── Dockerfile                 # Cloud Run / Antigravity Apps 多阶段静态镜像
├── deploy/nginx.conf.template # Nginx 端口模板、gzip 压缩与路由配置
├── start.bat                  # Windows 无窗口一键启动
├── shutdown.bat               # Windows 一键停止本地服务
├── live2d_hakimi/
│   ├── launch_studio.py       # 仅绑定本地回环的静态服务器与启动器
│   ├── start_studio.ps1       # PowerShell 启动入口
│   ├── studio/                # WebGL2 引擎、物理、骨骼、面捕前端源码
│   ├── assets/                # 34 拆分图层、双轨手部素材与预览图
│   └── scripts/               # 图层处理脚本 & 离线面捕依赖拉取脚本
└── .gitignore
```

## 开源致谢

- [MediaPipe Tasks Vision](https://github.com/google-ai-edge/mediapipe)（Apache-2.0）
- [1€ Filter](https://gery.casiez.net/1euro/)（BSD-3-Clause）
