# Astribot Navigation Standalone

这是一份从机器人主机工程中拆出的独立导航控制模块，包含：

- 世界坐标点到点和相对移动指令
- 浏览器可视化控制界面
- ROS LaserScan 快速建图
- 命名地点保存和按地点导航

默认命令使用 dry-run，不会连接机器人或下发运动指令。

## 本地 dry-run

```bash
cd /Users/tree/astribot_navigation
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

兼容外部 Agent 的四个导航接口已经封装在同一个 HTTP 服务中：`GET /status`、`GET /location`、`POST /go_to`、`POST /cancel`。`/go_to` 使用 `station` 查找 `data/quick_maps/waypoints.json` 中的保存点，并在后台执行；通过 `request_id` 和 `cancel_token` 可以取消。详细字段见 `docs/navigation.md`。
