// Execute real viewer handlers with a small DOM/canvas mock; no browser rendering claim.
const fs=require('fs'),vm=require('vm'),assert=require('assert'),path=require('path');
const file=path.join(__dirname,'plots/timeline_corrected.html'),html=fs.readFileSync(file,'utf8');
const payload=html.match(/<script id="payload" type="application\/json">([\s\S]*?)<\/script>/)[1];
const source=html.match(/<\/script><script>([\s\S]*?)<\/script>/)[1];
const parsed=JSON.parse(payload),els={};
function element(id){return {id,value:'',textContent:'',children:[],clientWidth:1400,
 append(x){this.children.push(x);if(id==='round'&&!this.value)this.value=String(x.value)},
 set innerHTML(x){this.children=[];if(id==='round')this.value=''},get innerHTML(){return ''},
 getContext(){return new Proxy({}, {get:()=>()=>{},set:()=>true})},
 getBoundingClientRect(){return {left:0,top:0}},addEventListener(){}}}
for(const id of ['dataset','round','phase','segment','reset','zoomin','zoomout','chart','tip','caption','segments','batches','legend','payload'])els[id]=element(id);
els.dataset.value='on';els.phase.value='draft1';els.segment.value='all';els.payload.textContent=payload;
const context={document:{getElementById:id=>els[id],createElement:()=>element('td')},window:{},devicePixelRatio:1,console};
vm.createContext(context);vm.runInContext(source,context,{timeout:10000});
const expected=parsed.data.on.phases.find(p=>p.round===2&&p.phase==='draft'&&p.draft===1);
assert.deepStrictEqual(Array.from(context.window.timelineState.view),[expected.a,expected.b]);
const gpuStart=Math.min(...parsed.data.on.segments.filter(s=>s.round===2&&s.phase==='draft'&&s.draft===1).map(s=>s.start_ms));
const before=parsed.data.on.events.filter(e=>e[2]===5&&e[0]>=expected.a&&e[1]<=gpuStart);
assert(before.length>0,'Regression: full draft window must include pre-S0 phase1 DMA');
const span=expected.b-expected.a;els.zoomin.onclick();assert(Math.abs((context.window.timelineState.view[1]-context.window.timelineState.view[0])-span/2)<1e-8);
els.reset.onclick();
els.dataset.value='diagnostic';els.dataset.onchange();assert.equal(els.batches.children.length,5);
const diagD1=parsed.data.diagnostic.phases.find(p=>p.round===2&&p.phase==='draft'&&p.draft===1);
const lastBatch=parsed.data.diagnostic.batches.find(b=>b.round===2&&b.draft===1&&b.frontier===47);
els.batches.children.at(-1).onclick();
const times=context.window.timelineState.view,allCopies=parsed.data.diagnostic.events.filter(e=>e[5]===lastBatch.id);
assert(times[1]>diagD1.b,'Batch navigation must cross the source-call boundary');
assert(allCopies.every(e=>e[0]>=times[0]&&e[1]<=times[1]));
els.dataset.value='off';els.dataset.onchange();assert.equal(els.batches.children.length,0);assert.equal(els.segments.children.length,4);
const report={script_executed:true,full_draft_window_includes_phase1:true,zoom_and_reset:true,
 diagnostic_batch_rows:5,follow_batch_covers_all_dma_across_calls:true,off_selection:true,
 validation_method:'Node VM with DOM/canvas mock; static PNGs separately inspected, no headless-browser rendering check'};
fs.writeFileSync(path.join(__dirname,'plots/viewer_validation.json'),JSON.stringify(report,null,2)+'\n');console.log(report);
