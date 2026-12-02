# Astribot S1 command navigation

The SDK chassis state and command are an absolute pose [x, y, yaw] in the
Astribot world frame. This is a local robot world frame, not GPS longitude and
latitude. The controller in decision/navigation/controller.py converts relative
commands to that frame and interpolates bounded waypoints.

Offline planning:

    python tools/astribot_navigation.py relative --forward-m 1 --turn-deg 20
    python tools/astribot_navigation.py goto --x 1.0 --y 0.5 --yaw-deg 90
    python -m unittest discover -s tests -p "test_navigation_controller.py" -v

The default development backend is in-memory dry-run. The live backend uses a ROS 2 bridge on the Orin control host.

HTTP command interface:

    python tools/astribot_navigation.py server --port 8877
    curl http://127.0.0.1:8877/status
    curl -X POST http://127.0.0.1:8877/command -H 'Content-Type: application/json' -d '{"command":"relative","forward_m":1.0,"left_m":0.0,"turn_deg":20.0}'

Commands are goto, relative, and stop.

Real robot mode requires the ROS-capable control host and vendor SDK
environment. It is locked behind explicit flags:

    python tools/astribot_navigation.py --backend ros2-ssh --enable-motion --confirm-motion MOVE server --host 127.0.0.1 --port 8877

Before enabling motion, verify the chassis is clear, the emergency stop is
reachable, upper-body control is stopped or safely coordinated, and the
operator has a manual stop path. Start with a small relative command and
observe the measured pose. Defaults are 0.15 m/s, 15 deg/s, and 2 cm waypoint
spacing.

## Browser control UI

Start the same server and open http://127.0.0.1:8877/ in a browser:

    python tools/astribot_navigation.py server --port 8877

The UI shows world pose, active/result state, quick movement buttons, relative
commands, world-frame A-to-B targets, and an emergency stop button. It polls
/status and sends JSON commands to /command. The page does not bypass the
backend motion lock.

The controller applies smoothstep position and yaw profiles (budgeting the
1.5x peak smoothstep derivative so actual velocity stays within configured
limits) with linear and angular acceleration limits. During feedback hold, it
holds `goal` monotonically while enforcing a 0.15 m / 12 deg tracking-error
cutoff; the ROS 2 bridge also applies a final 0.02 m / 3 degree per-command
clamp. This prevents a delayed feedback sample or a new target from becoming a
large desired-position jump.

Click `启用键盘控制` before using `W/A/S/D` or the arrow keys (`Q/E` also
rotate). Each key press sends one small relative step in series. Releasing the
last key, pressing Space or Esc, or leaving the page sends the stop command.
Input fields do not capture movement keys.

## Quick map capture

The browser UI has a Quick Map section. On a ROS-capable robot control host,
activate the LiDAR and run the server in SDK mode:

    python tools/astribot_navigation.py --backend sdk --enable-motion --confirm-motion MOVE server --port 8877 --lidar-topic /astribot_lidar/left_scan

Open the browser UI, click Start Capture, manually drive around the room, then
click Stop and Save Map. The default output directory is data/quick_maps and
contains quick_map.pgm, quick_map.yaml, and quick_map.json.

This mapper registers LaserScan points against the Astribot world pose. It is
intended for quick manual mapping and does not perform loop closure or global
SLAM optimization. Check the generated map before using it for autonomous
navigation.

The browser map view shows live radar points, the robot path, and the current
obstacle points. Select `补墙` or `擦除`, click the canvas, and then choose
`保存当前编辑` to write the edited map files again.

For a nearby map with minimal setup, keep the robot stationary and click
`快速扫描 8 秒`. The capture is limited to a four-metre local window, merges
repeated returns into map cells, filters the robot's near-field reflection,
and removes isolated points before writing `quick_map.pgm/.yaml/.json`.
`开始采集` remains available for a slow manual drive around a larger local
area.

The map editor uses a light theme and loads an existing map beside the live
radar view. `--near-field-radius` (default 0.35 m) removes the robot's own
near-field reflections from the displayed radar points only; it does not turn
off the chassis safety or collision mechanisms.

`探索预览` finds frontier candidates from the saved occupancy grid and marks
them in amber on the live map. The `开始自主探索` action is deliberately
guarded until a validated obstacle-inflated planner, fresh-scan watchdog, and
operator-confirmed execution loop are installed. It never sends motion
commands in the current build.

## Visual relocalization compensation

The service also exposes read-only visual reference matching. At a known pose,
save a camera frame with `POST /localization/current-reference`; later run
`POST /localization/current-match`. Upload equivalents are
`POST /localization/reference` and `POST /localization/match`. The matcher returns the best reference,
image score, pose consistency, and a bounded fused pose candidate. It accepts a
match only when the image score and the difference from the radar pose pass
their thresholds. The result is a candidate for a localization filter; this
module does not publish a chassis command or silently teleport the navigation
state. The ROS 2 bridge can use the Orin head RGB-D compressed image topic
`/astribot_camera/head_rgbd/color_compress/compressed`; the browser also keeps
PNG/JPEG upload controls as a fallback. The current match returns a bounded
correction candidate and never overwrites the chassis pose automatically.

## Named places

While the robot is at a location, use the UI to save a name such as
咖啡机旁 or 餐桌边. The names are stored in
data/quick_maps/waypoints.json. Later the command API can send:

    {"command":"goto_place","name":"咖啡机旁"}

The CLI equivalents are:

    python tools/astribot_navigation.py save-place 咖啡机旁
    python tools/astribot_navigation.py places
    python tools/astribot_navigation.py goto-place 咖啡机旁

A natural-language assistant can translate “去咖啡机旁” into this named
command after the place has been recorded.

## Four-plus-one navigation contract

The service also exposes the 4+1 HTTP contract used by the external agent. Start
the same server on the requested port when a separate navigation service
endpoint is needed:

    python tools/astribot_navigation.py --backend ros2-ssh --orin-host 192.168.0.11 --enable-motion --confirm-motion MOVE server --host 0.0.0.0 --port 8002

Real motion backends (`ros2-ssh` and `sdk`) both require `--enable-motion --confirm-motion MOVE`.

`GET /status` returns `200` with `state`, `location`, `station`, `pose` (`[x, y, yaw_rad]`),
`request_id`, `error`, and `meta` (`capabilities`, `dry_run`, `last_result`); legacy UI fields
(`active`, `pose_dict`, `goal`, `last_result`, `last_error`, `dry_run`) remain present.
`state` is `ready`, `navigating`, `stopping`, or `error`. Only `ready` accepts a new request.

`GET /location` returns `200` with the measured local pose (`[x, y, yaw_rad]`) and nearest
matching waypoint in `waypoints.json` (within `0.08 m` and `10 deg`, or `""` when unknown):

    {"ok":true,"station":"咖啡机旁","pose":[0.2,0.1,0.0],"error":null}

`POST /go_to` accepts a named station (or `metadata.station_name` / `metadata.pose`) and
**blocks synchronously** until the chassis arrives, is cancelled, times out, or errors:

    {"step":"go_to_station","station":"咖啡机旁","timeout_s":60,"request_id":"nav-001","deadline_ms":0,"cancel_token":"","metadata":{}}

`deadline_ms` is optional (`0` or `null` defers to `timeout_s`); when both `timeout_s` and a
positive Unix-ms `deadline_ms` are provided, the earlier deadline wins. Arrived returns `200`
with `ok: true`, `station`, measured `pose` (`[x, y, yaw_rad]`), `latency_ms`, and `error: null`.
Busy returns `409` with `error: "navigation_busy"` and `meta.failure_case: "service_busy"`.
Cancelled or timed-out returns `200` with `ok: false`, `station: ""`, and `error: "cancelled"`
or `"navigation_timeout"`.

`POST /move_relative` executes a **synchronous / blocking** bounded body-frame micro-adjustment
(REP-103: `+forward_m` forward, `+left_m` left, `+turn_deg` CCW):

    {"step":"align_station","forward_m":0.05,"left_m":-0.03,"turn_deg":2.0,"timeout_s":10,"request_id":"nudge-001"}

Hard server safety limits reject values outside `|forward_m| <= 0.50`, `|left_m| <= 0.50`, or
`|turn_deg| <= 45.0` with HTTP `400`. Responses return `ok`, `request_id`, `station` (preserving
the active station or `metadata.station` on success), measured `pose` (`[x, y, yaw_rad]`),
`delta`, `latency_ms`, and `error`.

`POST /cancel` accepts optional `request_id` and `cancel_token`:

    {"request_id":"nav-001","cancel_token":""}

Cancellation is always idempotent (`200 {"ok": true, ...}`): whether idle or
navigating, a matching (or empty) `request_id` and matching (or empty)
`cancel_token` immediately triggers a serialized chassis stop — on `ros2-ssh`,
a 50 Hz 12-frame `mode=1` **hold-current-measured-pose** burst (`[cur_x, cur_y,
cur_yaw, 0,0,0, 0,0,0]`, never `mode=2 [0,0,0]`, so other SDK clients are never
poisoned toward origin). Server shutdown uses `cancel_if_active(closing=True)`,
emitting zero chassis packets when idle. Legacy `/command` requests share the
same lock so browser controls cannot race with `/go_to` or `/move_relative`.
