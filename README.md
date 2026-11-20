# starbucks-agent

单桌咖啡遥操。LLM 从订单识别饮品和规格，Agent 按饮品 YAML 补齐默认值、计算用量，依次把动作指令发到工作站。遥操员执行，多模态 LLM 用 head 画面验收。当前配方全程在同一张桌面完成。

默认热拿铁（中杯、标准糖）有七个动作：取杯贴标放柜台 → 小杯放在出液口下、按键接浓缩 → 加糖浆并倒奶 → 浓缩倒入饮用杯 → 压盖 → 打包 → 交付。无糖时第三步只倒奶，有冰时在压盖前加冰。

每个遥操动作先用 20 秒采集 head 过程帧，再把当前大图和最多四张历史小图拼成一张，连同步骤指令和验收判据发给视觉模型。模型返回未完成时，Agent 立即取新帧继续识别，直到确认完成才下发下一条指令。遥操员可随时手动停止。

## 启动

Windows（有线 `192.168.0.4`）、工作站（有线 `192.168.0.3`）和机器人接在同一台交换机上。两台电脑都直接从 Orin（`192.168.0.11:8003`）取 head 画面，遥操指令由工作站（`192.168.0.3:8001`）接收。

Python 3.10+，新环境在项目目录执行 `python -m pip install -e .`。Windows 和 Linux 共用同一套代码，每次只运行一个 Agent。两种部署的命令、页面和 Wi-Fi 地址见[启动手册](docs/启动手册.md)。请求和返回值见[接口文档](docs/接口说明.md)。

## 配置

- [default.yaml](config/default.yaml) 管理服务地址、模型、通信超时和默认动作指令。`runtime.max_visual_polls_per_step` 默认 `0`，表示持续识别。
- [饮品配方](config/drinks) 管理规格、步骤、等待时间和视觉判据。新增制作步骤默认使用 head 多帧拼图，`timeout_s` 决定何时首次验收，`completion_check` 是本步判据。步骤内的 `instruction` 优先于默认指令。
- [scene.yaml](config/scene.yaml) 管理点位与导航开关；[recovery.yaml](config/recovery.yaml) 保留后续恢复策略，当前关闭。

等待时间优先使用饮品步骤的 `timeout_s` / `nav_timeout_s`，其次是可选的 `runtime.step_timeouts` / `runtime.nav_timeouts`（按步骤 ID 设置），最后取全局 `runtime.step_timeout_s` / `runtime.nav_timeout_s`。启用恢复后，可用顶层 `recovery_file` 指向其他策略文件，默认读取配置目录下的 `recovery.yaml`。

## 离线测试

```bash
python -m unittest discover -s tests -q
python -m starbucks_agent --impl mock --cups 1 --order "大杯拿铁"
```

网页和 CLI 共用 `starbucks_agent/app.py`。读代码可依次看 `plan.py`（生成配方和指令）、`engine.py`（按步调度）、`clients.py`（调用服务和拼图）。`web/index.html` 是下单页，`services/vla_stub/index.html` 是遥操员指令页。

CLI 将杯次结果写入 `runs/`。每轮视觉识别日志在 `runs/services/vision.log`，查看命令见[启动手册](docs/启动手册.md)。部署交接信息见本机私有文件 `docs/PROJECT_CONTEXT.md`。

分享已提交的源码可执行 `git archive --format=zip -o ../starbucks-agent-source.zip HEAD`。直接压缩整个目录会带上本机的 SSH 交接资料和运行记录。
