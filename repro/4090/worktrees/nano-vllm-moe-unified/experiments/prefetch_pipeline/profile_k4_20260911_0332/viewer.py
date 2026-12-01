"""Write a standalone, offline SVG timeline explorer for every recorded segment."""
import json


def write_viewer(directory, data):
    lanes=['GPU','H2D','D2H','CPU','CPU queue','CPU result sync']
    payload={}
    for mode,d in data.items():
        origin=d['origin']
        names=list(dict.fromkeys(r['name'] for r in d['activities'] if r['lane'] in lanes))
        lookup={name:i for i,name in enumerate(names)}
        payload[mode]=dict(names=names,lanes=lanes,
            events=[[round((r['start']-origin)/1e6,6),round((r['end']-origin)/1e6,6),
                     lanes.index(r['lane']),lookup[r['name']]]
                    for r in d['activities'] if r['lane'] in lanes],
            segments=d['summary']['segment_rows'],
            rounds=[dict(id=int(r['name'].split('R')[-1]),start=(r['start']-origin)/1e6,
                         end=(r['end']-origin)/1e6) for r in d['rounds']])
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Qwen K=4 — GPU / PCIe / CPU profile</title>
<style>
body{font:15px system-ui,sans-serif;margin:24px;color:#243140;background:#fafbfc}
h1{font-size:24px}label{display:inline-block;margin:8px 18px 8px 0}select,button,input{font:inherit;padding:6px}
.box{background:white;border:1px solid #dce1e7;border-radius:8px;padding:16px;margin-top:16px}
svg{width:100%;min-width:850px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e6e9ed;padding:7px;text-align:right}th:first-child,td:first-child{text-align:left}
.note{color:#596575;font-size:13px;line-height:1.6}.scroll{overflow:auto}#tip{white-space:pre-wrap;overflow-wrap:anywhere;min-height:42px}
</style>
<h1>Qwen3-30B-A3B · fixed K=4 · 原生执行时间线</h1>
<p>选择任意轮次、draft 步骤和 segment；悬停查看实际活动的起止时间和时长。全部时间单位为 ms。</p>
<label>Prefetch <select id="mode"><option>off</option><option>on</option></select></label>
<label>Round（从 0 开始） <select id="round"></select></label>
<label>阶段 <select id="phase"><option value="all">完整轮次</option><option value="draft1">Draft 1</option><option value="draft2">Draft 2</option><option value="draft3">Draft 3</option><option value="draft4">Draft 4</option><option value="verify">Verify</option></select></label>
<label>Segment <select id="segment"><option value="all">全部</option><option>0</option><option>1</option><option>2</option><option>3</option></select></label>
<button id="reset">重置缩放</button><button id="zoom">放大中心 2 倍</button>
<div class="box scroll"><svg id="chart" viewBox="0 0 1400 430"></svg><div id="tip" class="note"></div></div>
<div class="box"><b id="caption"></b><div class="scroll"><table><thead><tr><th>Segment</th><th>执行包络</th><th>段前空隙</th><th>GPU kernel</th><th>GPU 无 kernel</th><th>H2D</th><th>D2H</th><th>CPU 计算</th><th>CPU 排队</th><th>CPU 结果同步</th><th>CPU routes</th></tr></thead><tbody id="rows"></tbody></table></div></div>
<p class="note">彩条表示真实 kernel、DMA 或原生函数执行区间。灰色表示该资源无活动，不能一概解释为等待 CPU。
CPU 计算仅统计有 CPU routes 的原生 expert forward，包含内部线程池调度和汇合；不包含外部排队、输入拷贝、预取线程或结果同步。
CPU result sync 是 CUDA host callback 中原生 TaskQueue::sync 的执行时间，包含等待与同步开销。
GPU、H2D、D2H 和 CPU 使用 Nsight 的同一时间轴；重叠区间按并集计时。Profiler 有扰动，本页不替代无 profiler 的 TPOT 对照。</p>
<script id="data" type="application/json">PAYLOAD</script><script>
const data=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
const colors=['#2769b0','#ef9737','#9461b7','#26905b','#c75a5a','#b0904a'];
let view=null, chosen=[];
function rounds(){const old=$('round').value;$('round').innerHTML='';for(const r of data[$('mode').value].rounds){let o=document.createElement('option');o.value=r.id;o.textContent=r.id;$('round').append(o)}if([...$('round').options].some(o=>o.value===old))$('round').value=old;select()}
function select(){const d=data[$('mode').value],r=+$('round').value,p=$('phase').value;$('segment').disabled=p==='all';if(p==='all')$('segment').value='all';const s=$('segment').value;
chosen=d.segments.filter(x=>x.round===r&&(p==='all'||p==='verify'&&x.phase==='verify'||p.startsWith('draft')&&x.phase==='draft'&&x.draft===+p.slice(5))&&(s==='all'||x.segment===+s));
if(!chosen.length){$('chart').innerHTML='';$('rows').innerHTML='';$('caption').textContent='输出末尾没有所选 draft / segment';return}
const rr=d.rounds.find(x=>x.id===r);view=p==='all'&&s==='all'?[rr.start,rr.end]:[Math.min(...chosen.map(x=>x.start_ms)),Math.max(...chosen.map(x=>x.end_ms))];
$('rows').innerHTML='';for(const x of chosen){const tr=document.createElement('tr');for(const key of ['uid','elapsed_ms','gap_before_ms','gpu_busy_ms','gpu_idle_ms','h2d_busy_ms','d2h_busy_ms','cpu_busy_ms','cpu_queue_busy_ms','cpu_result_sync_busy_ms','cpu_routes']){const td=document.createElement('td');td.textContent=typeof x[key]==='number'?(key==='cpu_routes'?x[key]:x[key].toFixed(3)):x[key];tr.append(td)}$('rows').append(tr)}draw()}
function draw(){const d=data[$('mode').value],svg=$('chart'),a=view[0],b=view[1],W=1190,x0=180,scale=W/(b-a);svg.innerHTML='';
function el(type,attrs,text){const e=document.createElementNS('http://www.w3.org/2000/svg',type);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;svg.append(e);return e}
for(let i=0;i<6;i++){const y=70+i*48;el('text',{x:5,y:y+20,'font-size':14},d.lanes[i]);el('rect',{x:x0,y,width:W,height:28,fill:'#f0f1f3'})}
for(let i=0;i<=10;i++){const t=a+(b-a)*i/10,x=x0+W*i/10;el('line',{x1:x,x2:x,y1:57,y2:370,stroke:'#d8dde4','stroke-width':.5});el('text',{x,y:395,'text-anchor':'middle','font-size':12},(t-a).toFixed(2))}
for(const s of chosen){const start=Math.max(a,s.start_ms),end=Math.min(b,s.end_ms);if(end<=start)continue;const label=s.phase==='verify'?'V S'+s.segment:'D'+s.draft+' S'+s.segment;el('text',{x:x0+((start+end)/2-a)*scale,y:35,'text-anchor':'middle','font-size':12},label)}
for(const e of d.events){if(e[0]>=b||e[1]<=a)continue;const start=Math.max(e[0],a),end=Math.min(e[1],b),rect=el('rect',{x:x0+(start-a)*scale,y:70+e[2]*48,width:(end-start)*scale,height:28,fill:colors[e[2]]});
rect.onmouseenter=()=>{$('tip').textContent=d.lanes[e[2]]+' · '+d.names[e[3]]+'\\n开始 '+e[0].toFixed(6)+' · 结束 '+e[1].toFixed(6)+' · 时长 '+(e[1]-e[0]).toFixed(6)+' ms（相对 decode 开始）'};}
$('caption').textContent='Prefetch '+$('mode').value.toUpperCase()+' · Round '+$('round').value+' · 当前窗口 '+(b-a).toFixed(3)+' ms · 表格为完整 segment 的统计';
el('text',{x:775,y:425,'text-anchor':'middle','font-size':13},'Time from current window start (ms)')}
$('mode').onchange=rounds;for(const id of ['round','phase','segment'])$(id).onchange=select;$('reset').onclick=select;$('zoom').onclick=()=>{if(view){const m=(view[0]+view[1])/2,w=(view[1]-view[0])/4;view=[m-w,m+w];draw()}};rounds();
</script></html>'''
    (directory/'timeline.html').write_text(html.replace('PAYLOAD',json.dumps(payload,separators=(',',':')).replace('<','\\u003c')))
