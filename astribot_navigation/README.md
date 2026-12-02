# Astribot Navigation Standalone

这是一份从机器人主机工程中拆出的独立导航控制模块，包含：

- 世界坐标点到点和相对移动指令
- 浏览器可视化控制界面
- ROS LaserScan 快速建图
- 命名地点保存和按地点导航

默认命令使用 dry-run，不会连接机器人或下发运动指令。

## 本地 dry-run

```bash
cd astribot_navigation
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 tools/astribot_navigation.py server --port 8877
```

浏览器打开 `http://127.0.0.1:8877/`。

## 常用指令

```bash
python3 tools/astribot_navigation.py relative --forward-m 1 --turn-deg 20
python3 tools/astribot_navigation.py goto --x 1 --y 0.5 --yaw-deg 90
python3 tools/astribot_navigation.py places
python3 tools/astribot_navigation.py save-place 咖啡机旁
python3 tools/astribot_navigation.py goto-place 咖啡机旁
```

## 真机运行

当前咖啡机器人可优先使用 ROS 2 SSH 后端，由本机通过 SSH 在 Orin 上运行一个最小 ROS 2 桥：

```bash
python3 tools/astribot_navigation.py \
  --backend ros2-ssh --enable-motion --confirm-motion MOVE \
  server --port 8877
```

如果在 ROS Noetic 和 Astribot SDK 已安装的控制主机上运行，也可以使用 SDK 后端：

```bash
python3 tools/astribot_navigation.py \
  --backend sdk --enable-motion --confirm-motion MOVE \
  server --port 8877
```

快速建图使用 ROS LaserScan 和 Astribot 世界坐标，导出 PGM/YAML/JSON/SVG；它是手动驾驶采集的快速占据栅格图，不包含回环优化。

兼容外部 Agent 的 4+1 导航接口已封装在同一个 HTTP 服务中：`GET /status`、`GET /location`、`POST /go_to`、`POST /move_relative`、`POST /cancel`（另提供 `/scene`、`/origin/*`、`/speed`、`/places/*`、`/routes/*`、`/zones/*`）。`/go_to` 查找 `data/quick_maps/waypoints.json`（及 `routes.json` 折线）并**同步阻塞**直到到达、取消或超时；`/move_relative` 提供有界本体相对微调；真机 `ros2-ssh` 具备底盘话题独占门禁、跟踪偏差熔断与 `mode=1` 当前实测位姿原地保持刹停（空闲关闭零发包）。详细字段见 `docs/navigation.md`。
