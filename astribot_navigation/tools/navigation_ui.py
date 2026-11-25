"""Embedded browser UI for the Astribot navigation command server."""

INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Astribot 导航控制</title>
<style>
:root{color-scheme:light;--bg:#f4f7fb;--panel:#ffffff;--line:#d7e0eb;--text:#1f2a37;--muted:#64748b;--blue:#2563eb;--green:#159d68;--red:#d94355;--amber:#b7791f}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(135deg,#f8fbff 0%,#eef3f9 100%);color:var(--text);font:15px system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px}.top{display:flex;justify-content:space-between;gap:16px;align-items:flex-start;margin-bottom:18px}h1{margin:0 0 6px;font-size:26px}.subtitle{color:var(--muted)}.badge{border:1px solid var(--line);border-radius:999px;padding:8px 13px;white-space:nowrap;background:#fff}.badge.live{border-color:#e8a3ae;color:#a42a3b}.badge.dry{border-color:#e8c77d;color:#8a5a08}
.grid{display:grid;grid-template-columns:1.2fr .8fr;gap:16px}.card{background:rgba(255,255,255,.96);border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 8px 30px rgba(51,65,85,.10)}.card h2{font-size:17px;margin:0 0 14px}.status{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.metric{background:#f8fafc;border:1px solid var(--line);border-radius:11px;padding:11px}.metric label{display:block;color:var(--muted);font-size:12px;margin-bottom:5px}.metric strong{font-size:17px}
.controls{display:grid;grid-template-columns:repeat(3,86px);gap:10px;justify-content:center;align-items:center;margin:18px 0 10px}.btn{border:1px solid #c7d3e1;border-radius:11px;background:#f8fafc;color:var(--text);padding:12px 10px;font-size:15px;cursor:pointer;min-height:46px}.btn:hover{border-color:var(--blue);background:#eff6ff}.btn:active{transform:translateY(1px)}.btn.stop{background:#fff1f2;border-color:#e8a3ae;color:#a42a3b}.btn.turn{background:#eef2ff}.btn.active{background:#dbeafe;border-color:#75a7f5;color:#174ea6}.wide{grid-column:1/-1}.row{display:flex;gap:9px;flex-wrap:wrap;align-items:end}.field{flex:1;min-width:100px}.field label{display:block;color:var(--muted);font-size:12px;margin-bottom:5px}.field input{width:100%;border:1px solid var(--line);background:#fff;color:var(--text);border-radius:9px;padding:10px}.submit{background:#e8f1ff;border-color:#8db6ef;color:#174ea6}.notice{border-radius:10px;padding:10px 12px;background:#f1f5f9;color:var(--muted);margin-bottom:14px}.notice.live{background:#fff1f2;color:#a42a3b}.log{height:175px;overflow:auto;background:#f8fafc;border:1px solid var(--line);border-radius:10px;padding:10px;font:12px ui-monospace,SFMono-Regular,Menlo,monospace;color:#334155}.hint{color:var(--muted);font-size:12px;line-height:1.55;margin-top:10px}.map-dual{display:grid;grid-template-columns:1fr 1fr;gap:10px}.map-dual label{display:block;color:var(--muted);font-size:12px;margin:0 0 6px}.map-canvas{width:100%;height:340px;display:block;border:1px solid var(--line);border-radius:10px;background:#fff;touch-action:none}.map-tools{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0}.map-tools .metric{padding:8px 10px}.map-tools label{color:var(--muted);font-size:12px}
@media(max-width:800px){main{padding:14px}.grid{grid-template-columns:1fr}.map-dual{grid-template-columns:1fr}.status{grid-template-columns:1fr 1fr 1fr}.top{display:block}.badge{display:inline-block;margin-top:12px}}
</style>
</head>
<body>
<main>
  <div class="top">
    <div><h1>Astribot 导航控制</h1><div class="subtitle">世界坐标点到点与相对位移指令</div></div>
    <div id="mode" class="badge">连接中…</div>
  </div>
  <div id="notice" class="notice">正在读取控制器状态…</div>
  <section class="card" style="margin-bottom:16px">
    <h2>快速建图</h2>
    <div class="map-tools">
      <button class="btn submit" onclick="mapAction('/mapping/start')">开始采集</button>
      <button class="btn submit" onclick="mapAction('/mapping/quick-scan')">快速扫描 8 秒</button>
      <button class="btn stop" onclick="mapAction('/mapping/stop')">停止并保存地图</button>
      <button class="btn" onclick="mapAction('/mapping/save')">保存当前编辑</button>
      <button id="mapPan" class="btn active" onclick="setMapMode('pan')">平移/缩放</button>
      <button id="mapWall" class="btn" onclick="setMapMode('wall')">补墙</button>
      <button id="mapErase" class="btn" onclick="setMapMode('erase')">擦除</button>
      <button id="mapTarget" class="btn" onclick="setMapMode('target')">选目标点</button>
      <button id="mapGotoTarget" class="btn submit" onclick="gotoSelectedTarget()" disabled>前往选中点</button>
      <button id="mapClearTarget" class="btn" onclick="clearSelectedTarget()" disabled>清除目标</button>
      <div class="metric"><label>建图状态</label><strong id="mapState">—</strong></div>
      <div class="metric"><label>扫描帧数</label><strong id="mapScans">0</strong></div>
      <div class="metric"><label>激光射线</label><strong id="mapRays">0</strong></div>
    </div>
    <div class="map-dual">
      <div><label>实时雷达地图</label><canvas id="mapCanvas" class="map-canvas" aria-label="实时雷达点云和机器人轨迹"></canvas></div>
      <div><label>已有地图 / 编辑地图</label><canvas id="editCanvas" class="map-canvas" aria-label="已有地图和目标点编辑画布"></canvas></div>
    </div>
    <div class="hint">“快速扫描 8 秒”适合机器人停在原地快速得到附近简易地图；“开始采集”适合人工慢速绕行。左侧显示稀疏后的实时点云和轨迹，右侧加载已有地图。机器人近身回波只从可视化中滤除，底层碰撞保护保持启用。</div>
    <div class="row" style="margin-top:12px"><button class="btn submit" onclick="explorePreview()">探索预览</button><button class="btn" onclick="exploreStart()">开始自主探索</button><button class="btn stop" onclick="exploreStop()">停止探索</button><div class="metric"><label>探索状态</label><strong id="exploreState">未启动</strong></div><div class="metric"><label>前沿候选</label><strong id="exploreCandidates">0</strong></div></div>
    <div class="row" style="margin-top:12px"><div class="field"><label>视觉参考图（相机不可用时可上传）</label><input id="visionImage" type="file" accept="image/png,image/jpeg"></div><div class="field"><label>参考名称</label><input id="visionName" placeholder="例如：客厅入口"></div><button class="btn submit" onclick="saveCurrentVisualReference()">保存当前相机参考</button><button class="btn" onclick="matchCurrentVisualReference()">当前相机匹配</button><button class="btn" onclick="saveVisualReference()">上传图保存</button><button class="btn" onclick="matchVisualReference()">上传图匹配</button><div class="metric"><label>视觉定位</label><strong id="visionState">未匹配</strong></div></div>
    <div id="mapOutput" class="hint"></div>
  </section>
  <div class="grid">
    <section class="card">
      <h2>实时状态</h2>
      <div class="status">
        <div class="metric"><label>位置 X</label><strong id="x">—</strong> m</div>
        <div class="metric"><label>位置 Y</label><strong id="y">—</strong> m</div>
        <div class="metric"><label>朝向</label><strong id="yaw">—</strong> °</div>
        <div class="metric"><label>运行状态</label><strong id="active">—</strong></div>
        <div class="metric"><label>上次结果</label><strong id="result">—</strong></div>
        <div class="metric"><label>目标点</label><strong id="goal">—</strong></div>
      </div>
      <h2 style="margin-top:22px">快速移动</h2>
      <div class="row"><div class="field"><label>步长（米）</label><input id="step" type="number" value="0.10" min="0.01" max="1" step="0.01"></div><div class="field"><label>转角（度）</label><input id="turnStep" type="number" value="10" min="1" max="90" step="1"></div></div>
      <div class="controls">
        <button class="btn wide" onclick="relative(+step(),0,0)">前进 ↑</button>
        <button class="btn" onclick="relative(0,+step(),0)">左移 ←</button>
        <button class="btn stop" onclick="stopNow()">急停</button>
        <button class="btn" onclick="relative(0,-step(),0)">右移 →</button>
        <button class="btn wide" onclick="relative(-step(),0,0)">后退 ↓</button>
        <button class="btn turn" onclick="relative(0,0,+turnStep())">左转 ↺</button>
        <button class="btn turn" onclick="relative(0,0,-turnStep())">右转 ↻</button>
      </div>
      <div class="hint">“前进/左移”以机器人当前朝向为参考；正角度为逆时针旋转。</div>
      <div class="row" style="margin-top:12px"><button id="keyboardToggle" class="btn" onclick="toggleKeyboard()">启用键盘控制</button><div class="metric"><label>键盘状态</label><strong id="keyboardState">未启用</strong></div></div>
      <div class="hint">启用后点击页面空白处再使用：W/S 前后，A/D 横移，Q/E 或方向左右转；松开按键立即急停，空格或 Esc 也会急停。切换标签页会自动停止。</div>
      <h2 style="margin-top:24px">命名地点</h2>
      <div class="row">
        <div class="field"><label>地点名称</label><input id="placeName" placeholder="例如：咖啡机旁"></div>
        <button class="btn submit" onclick="savePlace()">保存地点</button>
      </div>
      <div id="placeButtons" class="row" style="margin-top:10px"></div>
    </section>
    <section class="card">
      <h2>相对位移</h2>
      <div class="row">
        <div class="field"><label>前进（米）</label><input id="forward" type="number" value="0" step="0.01"></div>
        <div class="field"><label>左移（米）</label><input id="left" type="number" value="0" step="0.01"></div>
        <div class="field"><label>转向（度）</label><input id="turn" type="number" value="0" step="1"></div>
        <button class="btn submit" onclick="relative(value('forward'),value('left'),value('turn'))">执行相对指令</button>
      </div>
      <h2 style="margin-top:24px">世界坐标目标点</h2>
      <div class="row">
        <div class="field"><label>X（米）</label><input id="gx" type="number" value="0" step="0.01"></div>
        <div class="field"><label>Y（米）</label><input id="gy" type="number" value="0" step="0.01"></div>
        <div class="field"><label>Yaw（度）</label><input id="gyaw" type="number" value="0" step="1"></div>
        <button class="btn submit" onclick="gotoPose()">移动到目标点</button>
      </div>
      <h2 style="margin-top:24px">指令日志</h2>
      <div id="log" class="log"></div>
      <div class="hint">网页模式由服务启动参数决定；真机服务通过 ROS 2 SSH 桥接到 Orin，页面保留急停入口。</div>
    </section>
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
let lastStatus=null;
const value = id => Number($(id).value || 0);
const fmt = (n,d=3) => Number.isFinite(Number(n)) ? Number(n).toFixed(d) : "—";
const log = msg => { const el=$("log"); el.textContent = new Date().toLocaleTimeString()+"  "+msg+"\n"+el.textContent; };
const step = () => Math.max(0.01, Math.min(1, value("step")));
const turnStep = () => Math.max(1, Math.min(90, value("turnStep")));
async function status(){
  try {
    const r=await fetch("/status"); const s=await r.json(); lastStatus=s;
    const dry=!!s.dry_run; $("mode").textContent=dry?"DRY-RUN":"真机模式";
    $("mode").className="badge "+(dry?"dry":"live");
    $("notice").textContent=dry?"当前为 dry-run，按钮只更新模拟位姿。":"真机控制已解锁，请确认现场安全。";
    $("notice").className="notice "+(dry?"":"live");
    const p=s.pose_dict||(Array.isArray(s.pose)?{x:s.pose[0],y:s.pose[1],yaw_rad:s.pose[2]}:s.pose)||{};
    $("x").textContent=fmt(p.x); $("y").textContent=fmt(p.y); $("yaw").textContent=fmt((p.yaw_rad||0)*180/Math.PI,1);
    $("active").textContent=s.active?"执行中":"空闲"; $("result").textContent=s.last_result||"—";
    $("goal").textContent=s.goal?fmt(s.goal.x)+", "+fmt(s.goal.y):"—";
  } catch(e) { $("mode").textContent="服务不可用"; $("mode").className="badge live"; }
}
async function placesStatus(){
  try {
    const r=await fetch("/places"); const places=await r.json(); const box=$("placeButtons"); box.innerHTML="";
    Object.keys(places).forEach(name => {
      const b=document.createElement("button"); b.className="btn"; b.textContent="去 "+name; b.onclick=()=>gotoPlace(name); box.appendChild(b);
    });
  } catch(e) {}
}
async function savePlace(){
  const name=($("placeName").value||"").trim(); if(!name){ log("请输入地点名称"); return; }
  try { const endpoint=selectedTarget?"/places/save-at":"/places/save"; const payload=selectedTarget?{name,...selectedTarget}:{name}; const r=await fetch(endpoint,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)}); const d=await r.json(); if(!r.ok) throw Error(d.error||"save place failed"); log("保存地点 "+name); $("placeName").value=""; selectedTarget=null; setSelectedTargetState(); await placesStatus(); drawExisting(); }
  catch(e){ log("保存地点错误: "+e.message); }
}
function setSelectedTargetState(){ const has=!!selectedTarget; $("mapGotoTarget").disabled=!has; $("mapClearTarget").disabled=!has; }
function clearSelectedTarget(){ selectedTarget=null; setSelectedTargetState(); log("已清除目标点"); drawExisting(); }
function gotoSelectedTarget(){ if(!selectedTarget){ log("请先在右侧地图选择目标点"); return; } log("前往选中点 "+selectedTarget.x.toFixed(2)+", "+selectedTarget.y.toFixed(2)); command({command:"goto",x:selectedTarget.x,y:selectedTarget.y,yaw_rad:selectedTarget.yaw_rad||0}); }
function gotoPlace(name){ command({command:"goto_place",name}); }
async function mapStatus(){
  try {
    const r=await fetch("/mapping/visual"); const m=await r.json();
    $("mapState").textContent=m.state||"—"; $("mapScans").textContent=m.scan_count||0; $("mapRays").textContent=m.ray_count||0;
    const out=m.output||{}; $("mapOutput").textContent=out.yaml?("地图已保存: "+out.yaml):((m.last_error||"") ? "建图提示: "+m.last_error : "");
    const first=!mapData; if(mapData?.exploration) m.exploration=mapData.exploration; if(mapData?.visualPose) m.visualPose=mapData.visualPose; mapData=m; if(first)fitMap(); drawMap(); drawExisting();
  } catch(e) { $("mapState").textContent="服务不可用"; }
}
async function explorationStatus(){
  try { const r=await fetch("/exploration/status"); const e=await r.json(); $("exploreState").textContent=e.last_error?((e.state||"状态")+"："+e.last_error):((e.state||"idle")); $("exploreCandidates").textContent=e.candidate_count||0; }
  catch(e) { $("exploreState").textContent="服务不可用"; }
}
function readVisionImage(){ return new Promise((resolve,reject)=>{ const file=$("visionImage").files?.[0]; if(!file){reject(Error("请选择一张相机图片"));return;} const reader=new FileReader(); reader.onload=()=>resolve(String(reader.result)); reader.onerror=()=>reject(Error("读取图片失败")); reader.readAsDataURL(file); }); }
async function saveVisualReference(){
  try { const image_base64=await readVisionImage(); const name=($("visionName").value||"").trim(); if(!name) throw Error("请输入参考名称"); const pose=lastStatus?.pose_dict||(Array.isArray(lastStatus?.pose)?{x:lastStatus.pose[0],y:lastStatus.pose[1],yaw_rad:lastStatus.pose[2]}:lastStatus?.pose)||{}; const r=await fetch("/localization/reference",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name,image_base64,x:pose.x||0,y:pose.y||0,yaw_rad:pose.yaw_rad||0})}); const d=await r.json(); if(!r.ok) throw Error(d.error||"reference failed"); $("visionState").textContent="已保存 "+(d.reference_count||0)+" 帧"; log("已保存视觉参考："+name); }
  catch(e){ $("visionState").textContent="保存失败"; log("视觉参考错误："+e.message); }
}
async function saveCurrentVisualReference(){
  try { const name=($("visionName").value||"").trim(); if(!name) throw Error("请输入参考名称"); const r=await fetch("/localization/current-reference",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name})}); const d=await r.json(); if(!r.ok) throw Error(d.error||"current reference failed"); $("visionState").textContent="已保存 "+(d.reference_count||0)+" 帧"; log("已保存当前相机参考："+name); }
  catch(e){ $("visionState").textContent="相机不可用"; log("当前相机参考错误："+e.message); }
}
async function matchCurrentVisualReference(){
  try { const r=await fetch("/localization/current-match",{method:"POST"}); const d=await r.json(); if(!r.ok) throw Error(d.error||"current match failed"); if(mapData&&d.fused_pose) mapData.visualPose=d.fused_pose; $("visionState").textContent=d.accepted?("匹配 "+(Number(d.confidence||0)*100).toFixed(0)+"%"):"未通过"; log("当前相机视觉定位："+(d.reason||"未知")+(d.fused_pose?"，候选 "+Number(d.fused_pose.x).toFixed(2)+","+Number(d.fused_pose.y).toFixed(2):"")); drawMap(); }
  catch(e){ $("visionState").textContent="相机不可用"; log("当前相机匹配错误："+e.message); }
}
async function matchVisualReference(){
  try { const image_base64=await readVisionImage(); const r=await fetch("/localization/match",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({image_base64})}); const d=await r.json(); if(!r.ok) throw Error(d.error||"match failed"); if(mapData&&d.fused_pose) mapData.visualPose=d.fused_pose; $("visionState").textContent=d.accepted?("匹配 "+(Number(d.confidence||0)*100).toFixed(0)+"%"):"未通过"; log("视觉定位："+(d.reason||"未知")+(d.fused_pose?"，候选 "+Number(d.fused_pose.x).toFixed(2)+","+Number(d.fused_pose.y).toFixed(2):"")); drawMap(); }
  catch(e){ $("visionState").textContent="匹配失败"; log("视觉定位错误："+e.message); }
}
async function explorePreview(){
  try { const r=await fetch("/exploration/preview",{method:"POST"}); const e=await r.json(); if(!r.ok) throw Error(e.error||"preview failed"); if(mapData) mapData.exploration=e; log("探索预览："+((e.candidate_count||0)+" 个前沿点")); await explorationStatus(); drawMap(); }
  catch(e){ log("探索预览错误："+e.message); }
}
async function exploreStart(){
  try { const r=await fetch("/exploration/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({confirmation:"EXPLORE"})}); const e=await r.json(); log(e.last_error||"探索未启动"); await explorationStatus(); }
  catch(e){ log("探索启动错误："+e.message); }
}
async function exploreStop(){
  try { const r=await fetch("/exploration/stop",{method:"POST"}); const e=await r.json(); log("探索已停止"); await explorationStatus(); }
  catch(e){ log("探索停止错误："+e.message); }
}
let mapData=null, mapMode="pan", mapView={cx:0,cy:0,scale:60}, mapDragging=false, mapMoved=false, mapLast={x:0,y:0}, selectedTarget=null;
function setMapMode(mode){ mapMode=mode; ["mapPan","mapWall","mapErase","mapTarget"].forEach(id=>$(id).classList.remove("active")); $(mode==="pan"?"mapPan":mode==="wall"?"mapWall":mode==="erase"?"mapErase":"mapTarget").classList.add("active"); }
function canvasPoint(canvas,x,y){ const r=canvas.getBoundingClientRect(); return {x:x-r.left,y:y-r.top}; }
function worldPoint(p,canvas){ return {x:mapView.cx+(p.x-canvas.clientWidth/2)/mapView.scale,y:mapView.cy-(p.y-canvas.clientHeight/2)/mapView.scale}; }
function screenPoint(p,canvas){ return {x:canvas.clientWidth/2+(p[0]-mapView.cx)*mapView.scale,y:canvas.clientHeight/2-(p[1]-mapView.cy)*mapView.scale}; }
function fitMap(){ const b=mapData?.existing?[(mapData.existing.origin[0]),(mapData.existing.origin[1]),mapData.existing.origin[0]+mapData.existing.width*mapData.existing.resolution_m,mapData.existing.origin[1]+mapData.existing.height*mapData.existing.resolution_m]:mapData?.bounds; if(!b)return; const c=$("mapCanvas"); mapView.cx=(b[0]+b[2])/2; mapView.cy=(b[1]+b[3])/2; mapView.scale=Math.max(20,Math.min(160,Math.min(c.clientWidth/(b[2]-b[0]),c.clientHeight/(b[3]-b[1]))*.86)); }
function prepareCanvas(c){const dpr=window.devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;if(c.width!==w*dpr||c.height!==h*dpr){c.width=w*dpr;c.height=h*dpr;}const g=c.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);g.fillStyle="#ffffff";g.fillRect(0,0,w,h);return {g,w,h};}
function drawMap(){const c=$("mapCanvas");if(!c)return;const {g,w,h}=prepareCanvas(c);if(!mapData)return;const drawPoints=(arr,color,size)=>{g.fillStyle=color;for(const p of(arr||[])){const q=screenPoint(p,c);if(q.x>=-5&&q.x<=w+5&&q.y>=-5&&q.y<=h+5){g.beginPath();g.arc(q.x,q.y,size,0,Math.PI*2);g.fill();}}};if(mapData.poses?.length){g.strokeStyle="#94a3b8";g.lineWidth=1.5;g.beginPath();mapData.poses.forEach((p,i)=>{const q=screenPoint(p,c);i?g.lineTo(q.x,q.y):g.moveTo(q.x,q.y);});g.stroke();}drawPoints(mapData.occupied,"#64748b",2);drawPoints((mapData.manual||[]).filter(p=>p[2]).map(p=>p.slice(0,2)),"#d94355",4);drawPoints(mapData.radar,"#2563eb",2);drawPoints((mapData.exploration?.candidates||[]).map(p=>[p.x,p.y]),"#d97706",5);if(mapData.robot){const p=screenPoint([mapData.robot.x,mapData.robot.y],c);g.save();g.translate(p.x,p.y);g.rotate(-mapData.robot.yaw);g.fillStyle="#159d68";g.beginPath();g.moveTo(12,0);g.lineTo(-8,-7);g.lineTo(-5,0);g.lineTo(-8,7);g.closePath();g.fill();g.restore();}if(mapData.visualPose){const p=screenPoint([mapData.visualPose.x,mapData.visualPose.y],c);g.strokeStyle="#7c3aed";g.lineWidth=2;g.beginPath();g.arc(p.x,p.y,10,0,Math.PI*2);g.moveTo(p.x-13,p.y);g.lineTo(p.x+13,p.y);g.moveTo(p.x,p.y-13);g.lineTo(p.x,p.y+13);g.stroke();}}
function drawExisting(){const c=$("editCanvas");if(!c)return;const {g,w,h}=prepareCanvas(c),e=mapData?.existing;if(!e){g.fillStyle="#64748b";g.font="14px system-ui";g.fillText("没有加载已有地图",16,24);return;}const drawCell=(cell,color)=>{const p=screenPoint([e.origin[0]+(cell[0]+.5)*e.resolution_m,e.origin[1]+(cell[1]+.5)*e.resolution_m],c);g.fillStyle=color;g.fillRect(p.x-e.resolution_m*mapView.scale/2,p.y-e.resolution_m*mapView.scale/2,Math.max(1,e.resolution_m*mapView.scale),Math.max(1,e.resolution_m*mapView.scale));};(e.free_cells||[]).forEach(p=>drawCell(p,"#f1f5f9"));(e.occupied_cells||[]).forEach(p=>drawCell(p,"#334155"));if(selectedTarget){const p=screenPoint([selectedTarget.x,selectedTarget.y],c);g.strokeStyle="#d94355";g.lineWidth=2;g.beginPath();g.moveTo(p.x-10,p.y);g.lineTo(p.x+10,p.y);g.moveTo(p.x,p.y-10);g.lineTo(p.x,p.y+10);g.stroke();}}
async function editMapPoint(point,occupied){ try{const r=await fetch("/mapping/edit",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({x:point.x,y:point.y,occupied})});const d=await r.json();if(!r.ok)throw Error(d.error||"map edit failed");mapData=d;drawMap();}catch(e){log("地图编辑错误: "+e.message);} }
const mapCanvas=$("mapCanvas"),editCanvas=$("editCanvas"); editCanvas.addEventListener("pointerdown",e=>{editCanvas.setPointerCapture(e.pointerId);mapDragging=true;mapMoved=false;mapLast={x:e.clientX,y:e.clientY};}); editCanvas.addEventListener("pointermove",e=>{if(!mapDragging)return;const dx=e.clientX-mapLast.x,dy=e.clientY-mapLast.y;if(Math.abs(dx)+Math.abs(dy)>3)mapMoved=true;if(mapMode==="pan"){mapView.cx-=dx/mapView.scale;mapView.cy+=dy/mapView.scale;drawMap();drawExisting();}mapLast={x:e.clientX,y:e.clientY};}); editCanvas.addEventListener("pointerup",e=>{mapDragging=false;if(!mapMoved){const world=worldPoint(canvasPoint(editCanvas,e.clientX,e.clientY),editCanvas);if(mapMode==="target"){selectedTarget={x:world.x,y:world.y,yaw_rad:mapData?.robot?.yaw||0};setSelectedTargetState();log("已选择目标点 "+world.x.toFixed(2)+", "+world.y.toFixed(2));drawExisting();}else if(mapMode!=="pan")editMapPoint(world,mapMode==="wall");}}); editCanvas.addEventListener("wheel",e=>{e.preventDefault();const before=worldPoint(canvasPoint(editCanvas,e.clientX,e.clientY),editCanvas);mapView.scale=Math.max(10,Math.min(400,mapView.scale*(e.deltaY<0?1.12:.89)));const after=worldPoint(canvasPoint(editCanvas,e.clientX,e.clientY),editCanvas);mapView.cx+=before.x-after.x;mapView.cy+=before.y-after.y;drawMap();drawExisting();},{passive:false}); window.addEventListener("resize",()=>{drawMap();drawExisting();});
async function mapAction(path){
  try { const r=await fetch(path,{method:"POST"}); const d=await r.json(); if(!r.ok) throw Error(d.error||"mapping failed"); log(path+" "+JSON.stringify(d)); await mapStatus(); }
  catch(e){ log("建图错误: "+e.message); }
}
async function command(payload,quiet=false){
  try { const r=await fetch("/command",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)}); const d=await r.json(); if(!r.ok) throw Error(d.error||"command failed"); if(!quiet) log(JSON.stringify(payload)); await status(); return d; }
  catch(e){ log("错误: "+e.message); }
}
function relative(forward_m,left_m,turn_deg){ command({command:"relative",forward_m,left_m,turn_deg}); }
function gotoPose(){ command({command:"goto",x:value("gx"),y:value("gy"),yaw_rad:value("gyaw")*Math.PI/180}); }
function stopNow(){ command({command:"stop"}); }
let keyboardEnabled=false, keyboardBusy=false, keyboardKeys=new Set(), keyboardTimer=null;
function keyboardTarget(e){ const tag=(e.target?.tagName||"").toLowerCase(); return tag==="input"||tag==="textarea"||tag==="select"||e.target?.isContentEditable; }
function keyboardVector(){
  const has=k=>keyboardKeys.has(k);
  let forward=(has("w")||has("arrowup")?1:0)-(has("s")||has("arrowdown")?1:0);
  let left=(has("a")?1:0)-(has("d")?1:0);
  let turn=(has("q")||has("arrowleft")?1:0)-(has("e")||has("arrowright")?1:0);
  if(forward) forward=Math.sign(forward)*Math.min(0.08,step());
  if(left) left=Math.sign(left)*Math.min(0.08,step());
  if(turn) turn=Math.sign(turn)*Math.min(5,turnStep());
  return {forward_m:forward,left_m:left,turn_deg:turn};
}
function scheduleKeyboard(){
  if(!keyboardEnabled||keyboardBusy||keyboardTimer||keyboardKeys.size===0)return;
  keyboardTimer=setTimeout(()=>{keyboardTimer=null; sendKeyboardStep();},20);
}
async function sendKeyboardStep(){
  if(!keyboardEnabled||keyboardBusy||keyboardKeys.size===0)return;
  const vector=keyboardVector(); if(!vector.forward_m&&!vector.left_m&&!vector.turn_deg)return;
  keyboardBusy=true; $("keyboardState").textContent="执行中";
  try { await command({command:"relative",...vector},true); }
  finally { keyboardBusy=false; if(keyboardEnabled&&keyboardKeys.size){ $("keyboardState").textContent="已启用"; scheduleKeyboard(); } }
}
function keyboardStop(){
  if(keyboardTimer){clearTimeout(keyboardTimer);keyboardTimer=null;}
  keyboardKeys.clear();
  if(keyboardEnabled){ $("keyboardState").textContent="已启用"; command({command:"stop"},true); }
}
function toggleKeyboard(){
  keyboardEnabled=!keyboardEnabled; keyboardKeys.clear();
  const button=$("keyboardToggle"); button.textContent=keyboardEnabled?"关闭键盘控制":"启用键盘控制"; button.classList.toggle("active",keyboardEnabled); $("keyboardState").textContent=keyboardEnabled?"已启用":"未启用";
  if(!keyboardEnabled) command({command:"stop"},true); else log("键盘控制已启用：WASD/QE 或方向键，松键急停");
}
window.addEventListener("keydown",e=>{ if(!keyboardEnabled||keyboardTarget(e))return; const key=e.key.toLowerCase(); if(["w","a","s","d","q","e","arrowup","arrowdown","arrowleft","arrowright"].includes(key)){e.preventDefault();keyboardKeys.add(key);scheduleKeyboard();} else if(key===" "||key==="escape"){e.preventDefault();keyboardStop();} });
window.addEventListener("keyup",e=>{ if(!keyboardEnabled||keyboardTarget(e))return; const key=e.key.toLowerCase(); if(keyboardKeys.delete(key)&&keyboardKeys.size===0)keyboardStop(); });
window.addEventListener("blur",()=>{ if(keyboardEnabled)keyboardStop(); });
status(); mapStatus(); placesStatus(); explorationStatus(); setInterval(status,700); setInterval(mapStatus,1000); setInterval(placesStatus,1500); setInterval(explorationStatus,1200);
</script>
</body>
</html>
"""
