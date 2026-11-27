# starbucks-agent

单桌咖啡遥操。LLM 从订单识别饮品和规格，Agent 按饮品 YAML 补齐默认值、计算用量，依次把动作指令发到工作站。遥操员执行，多模态 LLM 用 head 画面验收。当前配方全程在同一张桌面完成。

现场的美式和拿铁默认均为中杯、热、不另外加糖（加冰分热/少冰/正常冰/多冰，加糖分不另外加糖/少糖/标准糖/多糖）。默认六步：接单 → 取杯贴对应饮品标签并放柜台 → 用小杯接浓缩 → 倒牛奶并将奶盒放回桌面右侧、咖啡机左侧原位 → 将浓缩倒入饮用杯并把小杯放到正前方、饮用杯前方指定位置 → 压盖并把成品杯放到桌面中央偏前、白色底板左前方的最终位置。

点单时选加糖，Agent 在接浓缩后单独下发「加糖浆」，视觉确认后才下发「倒奶」。有冰时在压盖前增加「加冰」。杯型、糖度和冰量的用量保存在配方中，下发的遥操指令只描述动作。

每个遥操动作先按饮品 YAML 的 `timeout_s` 定期缓存 head 过程帧，再把当前大图（NOW）和最多六张历史小图（PAST `#1~#6`，2×3 排布）拼成 7 帧动态拼图，连同步骤指令、验收判据与 `completion_criteria` 分项发给视觉模型做全真聚合核验。当前视频调校值为取杯 30 秒、接浓缩 10 秒、倒奶 55 秒、倒浓缩 35 秒、压盖落位 40 秒，加糖和加冰为 20 秒。接浓缩、倒牛奶与倒入浓缩要求两张不同时间戳的视觉结果连续确认（`completion_confirmations: 2`），其余步骤默认一次确认。接浓缩要求历史帧可见手指按压咖啡机按键面板且 NOW 中右手已明显向左撤离；仅看到小杯到位而没有按键或萃取证据时不会通过。`timeout_s` 是首次验收的预留时间，不是失败截止时间；模型返回未完成时，Agent 立即取新帧继续识别，直到确认完成才下发下一条指令。遥操员可随时手动停止。

## 启动

Windows（有线 `192.168.0.4`）、工作站（有线 `192.168.0.3`）和机器人接在同一台交换机上。Orin（`192.168.0.11:8003`）提供 `head / torso` 双视角实时画面，工作站运行遥操桩（`8001`）、底盘导航桥接（`8002`）与统一控制台（`18765`；Linux 工作站用 `bash start.sh` / `bash stop.sh` 一键启停）。

Python 3.10+，新环境在项目目录执行 `python -m pip install -e .`。Windows 和 Linux 共用同一套代码，每次只运行一个 Agent。两种部署的命令、页面和 Wi-Fi 地址见[启动手册](docs/启动手册.md)。请求和返回值见[接口文档](docs/接口说明.md)。

## 配置

- [default.yaml](config/default.yaml) 管理服务地址、模型、通信超时和默认动作指令。`runtime.max_visual_polls_per_step` 默认 `0`，表示持续识别。
- [饮品配方](config/drinks) 管理规格、步骤、等待时间和视觉判据。新增制作步骤默认使用 head 7 帧动态拼图，`timeout_s` 决定何时首次验收，`completion_check` / `completion_criteria` / `completion_confirmations` 控制视觉核验。步骤内的 `instruction` 优先于默认指令。
- [scene.yaml](config/scene.yaml) 管理点位与导航开关；[recovery.yaml](config/recovery.yaml) 保留后续恢复策略，当前关闭。

等待时间优先使用饮品步骤的 `timeout_s` / `nav_timeout_s`，其次是可选的 `runtime.step_timeouts` / `runtime.nav_timeouts`（按步骤 ID 设置），最后取全局 `runtime.step_timeout_s` / `runtime.nav_timeout_s`。启用恢复后，可用顶层 `recovery_file` 指向其他策略文件，默认读取配置目录下的 `recovery.yaml`。

## 离线测试

```bash
python -m unittest discover -s tests -q
python -m starbucks_agent --impl mock --cups 1 --order "大杯拿铁"
```

网页和 CLI 共用 `starbucks_agent/app.py`。读代码可依次看 `plan.py`（生成配方和指令）、`engine.py`（按步调度）、`clients.py`（调用服务和拼图）。`web/index.html` 是集成了点单、实时相机与底盘导航的统一控制台，`services/vla_stub/vla_stub.py` 提供 8001 纯接口桩。

CLI 将杯次结果写入 `runs/`。每轮视觉识别日志在 `runs/services/vision.log`，查看命令见[启动手册](docs/启动手册.md)。部署交接信息见本机私有文件 `docs/PROJECT_CONTEXT.md`。

分享已提交的源码可执行 `git archive --format=zip -o ../starbucks-agent-source.zip HEAD`。直接压缩整个目录会带上本机的 SSH 交接资料和运行记录。
