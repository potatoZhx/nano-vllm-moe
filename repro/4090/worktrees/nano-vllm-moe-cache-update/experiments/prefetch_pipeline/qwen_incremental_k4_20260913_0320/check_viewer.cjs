// Exercise actual viewer handlers with DOM/canvas mocks; PNGs checked separately.
const fs=require('fs'),vm=require('vm'),assert=require('assert'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,'plots/timeline_corrected.html'),'utf8');
const payload=html.match(/<script id="payload" type="application\/json">([\s\S]*?)<\/script>/)[1];
const source=html.match(/<\/script><script>([\s\S]*?)<\/script>/)[1],data=JSON.parse(payload),els={};
function element(id){return {value:'',textContent:'',children:[],clientWidth:1600,
 append(x){this.children.push(x);if(id==='round'&&!this.value)this.value=String(x.value)},
 set innerHTML(x){this.children=[];if(id==='round')this.value=''},get innerHTML(){return ''},
 getContext(){return new Proxy({}, {get:()=>()=>{},set:()=>true})},
 getBoundingClientRect(){return {left:0,top:0}},addEventListener(){}}}
for(const id of ['dataset','round','phase','segment','reset','zoomin','zoomout','chart','tip','caption','segments','batches','legend','payload'])els[id]=element(id);
els.dataset.value='on';els.phase.value='draft1';els.segment.value='all';els.payload.textContent=payload;
const context={document:{getElementById:id=>els[id],createElement:()=>element('td')},window:{},devicePixelRatio:1,console};
vm.createContext(context);vm.runInContext(source,context,{timeout:20000});
const p=data.data.on.phases.find(p=>p.round===2&&p.phase==='draft'&&p.draft===1);
assert.deepStrictEqual(Array.from(context.window.timelineState.view),[p.a,p.b]);
assert.equal(els.batches.children.length,4);assert.equal(els.segments.children.length,4);
assert.equal(els.segments.children[0].children.length,14);
const originalSpan=p.b-p.a;els.zoomin.onclick();assert(Math.abs(context.window.timelineState.view[1]-context.window.timelineState.view[0]-originalSpan/2)<1e-8);els.reset.onclick();
els.batches.children[0].onclick();assert(context.window.timelineState.eventsInView>0);
const d2d=data.lanes.indexOf('D2D weights'),mapped=data.lanes.indexOf('GPU mapped read');
assert(data.data.on.events.some(e=>e[2]===d2d));assert(data.data.on.events.some(e=>e[2]===mapped));
els.phase.value='verify';els.phase.onchange();assert.equal(els.batches.children.length,4);
els.dataset.value='off';els.dataset.onchange();assert.equal(els.batches.children.length,0);assert.equal(els.segments.children.length,4);
const report={full_phase_window:true,on_draft_batches:4,on_verify_batches:4,segment_columns:14,
 packed_h2d_and_d2d_lanes:true,mapped_read_subset_lane:true,zoom_and_batch_navigation:true,
 method:'Node VM runs actual viewer JS with DOM/canvas mock; no browser pixel-rendering claim'};
fs.writeFileSync(path.join(__dirname,'plots/viewer_validation.json'),JSON.stringify(report,null,2)+'\n');console.log(report);
