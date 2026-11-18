# Orin 相机桥接

部署脚本：`/home/astribot/camera_bridge.py`（192.168.0.11）。只订阅 ROS 2 CompressedImage，不控制机器人。现场通过 `--topic head=/astribot_camera/head_rgbd/color_compress/compressed` 只订阅 head。需要其他视角时可重复指定 `--topic 名称=话题`；不传时使用脚本内的三路默认话题。

[启动和隧道](../../docs/启动手册.md) · [HTTP 接口](../../docs/接口说明.md)
