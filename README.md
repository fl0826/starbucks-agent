# starbucks-agent

单桌咖啡遥操。LLM 从订单识别饮品和规格，Agent 按饮品 YAML 补齐默认值、计算用量，依次把动作指令发到工作站。遥操员执行，多模态 LLM 用 head 画面验收。当前配方全程在同一张桌面完成。

默认热拿铁（中杯、标准糖）有七个动作：取杯贴标放柜台 → 小杯放在出液口下、按键接浓缩 → 加糖浆并倒奶 → 浓缩倒入饮用杯 → 压盖 → 打包 → 交付。无糖时第三步只倒奶，有冰时在压盖前加冰。

每个动作先等待配方指定的 `timeout_s`，再取新帧验收。接浓缩、倒奶、倒浓缩和打包使用过程拼图，其余动作默认看当前帧。未完成就继续取图；通过后结束当前指令会话，再下发下一条。遥操模式支持人工停止，未设整杯制作时限。

## 启动

Python 3.10+，新环境在项目目录执行 `python -m pip install -e .`。Windows 和 Linux 共用同一套代码，每次只运行一个 Agent。[启动手册](docs/启动手册.md)列出两种部署的命令和页面地址。请求和返回值见[接口文档](docs/接口说明.md)。

## 配置

- [default.yaml](config/default.yaml) 管理服务地址、模型、通信超时和默认动作指令。
- [饮品配方](config/drinks) 管理规格、步骤、等待时间和视觉判据。步骤内的 `instruction` 优先于默认指令。
- [scene.yaml](config/scene.yaml) 管理点位与导航开关；[recovery.yaml](config/recovery.yaml) 保留后续恢复策略，当前关闭。

## 离线测试

```bash
python -m unittest discover -s tests -q
python -m starbucks_agent --impl mock --cups 1 --order "大杯拿铁"
```

CLI 将结果写入 `runs/`。现场部署和 SSH 交接信息见本机私有文件 `docs/PROJECT_CONTEXT.md`。
