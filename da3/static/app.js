'use strict';
const $=id=>document.getElementById(id), all=sel=>[...document.querySelectorAll(sel)];
const paths={
 air:'M3 8h10a3 3 0 1 0-3-3M2 12h17a3 3 0 1 0-3-3M4 16h10a3 3 0 1 1-3 3',
 pin:'M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0M15 10a3 3 0 1 1-6 0a3 3 0 1 1 6 0',
 map:'M3 21V5l6-2 6 2 6-2v16l-6 2-6-2zM9 3v16M15 5v16',down:'M6 9l6 6 6-6',
 pause:'M8 5v14M16 5v14',play:'M6 4l13 8-13 8z',download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
 trend:'M2 18l7-7 4 4 9-10m-7 0h7v7',target:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M18 12a6 6 0 1 1-12 0 6 6 0 1 1 12 0M13 12a1 1 0 1 1-2 0 1 1 0 1 1 2 0',
 temp:'M9 14V5a3 3 0 1 1 6 0v9a5 5 0 1 1-6 0M12 10v8',rain:'M6 15a5 5 0 0 1 1-10 6 6 0 0 1 11 3 4 4 0 0 1 1 8M10 14l-2 5m7-5-3 8',
 gauge:'M3 18a10 10 0 1 1 18 0H3zm9-4 5-6',drop:'M12 2C8 8 5 11 5 15a7 7 0 1 0 14 0c0-4-3-7-7-13z',
 close:'M6 6l12 12M18 6 6 18',info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v6m0-10v.5'};
const icon=k=>'<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[k]+'"/></svg>';
all('[data-ico]').forEach(e=>e.innerHTML=icon(e.dataset.ico));
const {meta,history:demo}=window.DATA, names=meta.stations;
let idx=0,span=24,tab=0,paused=false,h=[],pos=58,point=-1,lastLive=null,online=false;
const fmt=(v,n=1)=>Number.isFinite(v)?v.toLocaleString('vi-VN',{maximumFractionDigits:n}):'—';
const dt=t=>t.slice(11,16)+' · '+t.slice(8,10)+'/'+t.slice(5,7)+'/'+t.slice(0,4);
const oneLater=t=>new Date(Date.parse(t)+9*3600000).toISOString().slice(0,19)+'+08:00';
const delta=(x,y)=>x==null||y==null?null:y-x;
const change=d=>d==null?'—':(d>0?'+':'')+fmt(d);
function errors(i){
 let a=[];for(let j=Math.max(1,h.length-24);j<h.length;j++){
 let actual=h[j].values[i][0],pred=h[j-1].pred[i];
 if(actual!=null&&pred!=null)a.push(Math.abs(actual-pred))}
 return [a.length?a.reduce((x,y)=>x+y,0)/a.length:null,a.length]
}
names.forEach((s,i)=>$('station').add(new Option(s,i)));
function segment(id,n){all('#'+id+' button').forEach((b,i)=>b.classList.toggle('on',n===i))}
function show(n){
 tab=n;segment('tabs',n);['overview','stations','models'].forEach((id,i)=>$(id).hidden=i!==n);
 $('title').textContent=['Chất lượng không khí','Mạng lưới quan trắc','Đánh giá mô hình'][n];render()
}
all('#tabs button').forEach((b,i)=>b.onclick=()=>show(i));
all('#range button').forEach((b,i)=>b.onclick=()=>{span=[12,24,48][i];point=-1;segment('range',i);draw()});
$('station').onchange=e=>{idx=+e.target.value;point=-1;render()};
$('order').onchange=$('split').onchange=()=>render();
$('details').onclick=$('status').onclick=()=>$('dialog').showModal();
$('close').onclick=()=>$('dialog').close();
$('api').hidden=!!window.STANDALONE;
$('pause').onclick=()=>{
 paused=!paused;$('pause').title=paused?'Tiếp tục':'Tạm dừng hiển thị';$('pause').setAttribute('aria-label',$('pause').title);
 $('pause').innerHTML=icon(paused?'play':'pause');$('pause').classList.toggle('active',paused);
 if(paused){$('badge').textContent='Đã tạm dừng';$('status').className=''}else update()
};
function render(){
 if(!h.length)return;
 const r=h.at(-1),v=r.values[idx],x=v[0],y=r.pred[idx],d=delta(x,y),[e,n]=errors(idx);
 $('clock').textContent=dt(r.time);$('site').textContent=names[idx]+' · '+r.time.slice(11,16);
 $('now').textContent=fmt(x);$('next').textContent=fmt(y);
 $('delta').textContent=y==null?'Chưa đủ dữ liệu tại trạm':oneLater(r.time).slice(11,16)+' · '+(d===0?'Không đổi':change(d)+' µg/m³');
 $('mae').textContent=fmt(e,2);$('pairs').textContent='MAE 24 giờ · '+n+' cặp số liệu';
 $('weather').innerHTML=[['temp','Nhiệt độ',6,'°C'],['air','Tốc độ gió',10,'m/s'],['gauge','Áp suất',7,'hPa'],['drop','Điểm sương',8,'°C'],['rain','Lượng mưa',9,'mm']].map(([k,s,j,u])=>'<div><span>'+icon(k)+s+'</span><b>'+fmt(v[j])+' '+u+'</b></div>').join('');
 if(tab===0)draw();
 if(tab===1){
 let order=$('order').selectedIndex,li=names.map((_,i)=>i),val=i=>order===2?r.pred[i]:r.values[i][0];if(order!==1)li.sort((a,b)=>(val(b)??-1)-(val(a)??-1));
 $('rows').innerHTML=li.map(i=>'<tr class="'+(idx===i?'selected':'')+'"><td><button data-id="'+i+'">'+names[i]+'</button></td><td>'+fmt(r.values[i][0])+'</td><td>'+fmt(r.pred[i])+'</td><td>'+change(delta(r.values[i][0],r.pred[i]))+'</td><td>'+fmt(errors(i)[0],2)+'</td></tr>').join('');
 all('#rows button').forEach(b=>b.onclick=()=>{idx=+b.dataset.id;$('station').value=idx;show(0);window.scrollTo(0,0)})
 }
 if(tab===2){
 let k=$('split').selectedIndex,scores=[meta.test,meta.validation,meta.by_station[names[idx]]][k];
 $('modelname').textContent='Mô hình đang dùng · '+meta.selected;
 $('scope').textContent=(k===2?names[idx]:'Tất cả trạm')+' · '+(k===1?'01/2016 – 08/2016':'09/2016 – 02/2017')+' · Xếp theo RMSE tăng dần';
 $('scores').innerHTML=Object.entries(scores).sort((a,b)=>a[1].rmse-b[1].rmse).map(([key,s])=>'<tr class="'+(key===meta.selected?'selected':'')+'"><td>'+key+'</td><td>'+fmt(s.mae,2)+'</td><td>'+fmt(s.rmse,2)+'</td><td>'+fmt(s.r2,4)+'</td><td>'+fmt(s.n)+'</td></tr>').join('');
 $('meaning').textContent='Dòng xanh là mô hình có RMSE thấp nhất trên tập kiểm định chung. MAE và RMSE tính bằng µg/m³, càng thấp càng tốt. Persistence giữ số đo hiện tại, Lag 1 dùng số đo cách đây một giờ.'
 }
}
function series(){
 const list=h.map((r,i)=>[r.time,r.values[idx][0],h[i-1]?.pred[idx]??null]).slice(-span);
 const last=h.at(-1);list.push([oneLater(last.time),null,last.pred[idx]]);return list
}
$('export').onclick=()=>{
 const rows=[['station','time_utc_plus_8','observed_pm25','forecast_for_time','absolute_error']];
 names.forEach((s,i)=>{h.forEach((r,j)=>{const y=h[j-1]?.pred[i],x=r.values[i][0];rows.push([s,r.time,x,y,x==null||y==null?'':Math.abs(y-x).toFixed(4)])});rows.push([s,oneLater(h.at(-1).time),'',h.at(-1).pred[i],''])});
 let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\n')],{type:'text/csv'}));a.download='AirScope-'+h.at(-1).time.slice(0,10)+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
};
const can=$('chart'),tip=$('tip');
function draw(){
 if(!h.length||tab!==0)return;
 const c=can.getContext('2d'),w=can.clientWidth,H=can.clientHeight,r=window.devicePixelRatio||1;
 can.width=w*r;can.height=H*r;c.scale(r,r);
 let a=series(),n=a.length-1,max=Math.max(4,...a.flatMap(z=>z.slice(1))),unit=10**Math.floor(Math.log10(max/4)),step=Math.ceil(max/(unit*4))*unit;
 let X=i=>38+(w-59)*i/n,Y=v=>H-30-(H-46)*v/(4*step);
 c.font='13px -apple-system,Arial,sans-serif';c.textAlign='right';c.fillStyle='#60718a';
 for(let i=0;i<=4;i++){let y=Y(i*step);c.fillText(fmt(i*step),30,y+4);c.beginPath();c.moveTo(38,y);c.lineTo(w-17,y);c.strokeStyle='#e6ecf6';c.stroke()}
 c.textAlign='center';const ticks=Math.min(n,w<420?4:6);for(let j=0;j<=ticks;j++){let i=Math.round(j*n/ticks);c.fillText(a[i][0].slice(11,16),X(i),H-6)}
 for(let k of [1,2]){
  let color=k===1?'#0a77f7':'#8954ec',grad=c.createLinearGradient(0,5,0,H-26);grad.addColorStop(0,'#2587ff47');grad.addColorStop(1,'#2587ff03');
  for(let i=0;i<=n;){if(a[i][k]==null){i++;continue}let start=i;c.beginPath();c.moveTo(X(i),Y(a[i][k]));
   while(i<n&&a[i+1][k]!=null){i++;c.lineTo(X(i),Y(a[i][k]))}
   c.lineJoin='round';c.lineCap='round';c.setLineDash(k===2?[5,5]:[]);c.lineWidth=2.7;c.strokeStyle=color;c.stroke();c.setLineDash([]);
   if(k===1){c.lineTo(X(i),Y(0));c.lineTo(X(start),Y(0));c.closePath();c.fillStyle=grad;c.fill()}
   for(let q of new Set([i,point]))if(q>=start&&q<=i){c.beginPath();c.arc(X(q),Y(a[q][k]),4.8,0,Math.PI*2);c.fillStyle=color;c.fill();c.strokeStyle='white';c.lineWidth=1.8;c.stroke()}
   i++
  }
 }
 tip.hidden=point<0||point>n;
 if(!tip.hidden){const [t,x,y]=a[point];tip.innerHTML=dt(t)+'<br>Quan trắc &nbsp; '+fmt(x)+'<br>Dự báo &nbsp; '+fmt(y);tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,X(point)+10))+'px'}
}
can.onpointermove=e=>{point=Math.max(0,Math.min(series().length-1,Math.round((e.offsetX-38)/(can.clientWidth-59)*(series().length-1))));draw()};
can.onpointerleave=()=>{point=-1;draw()};new ResizeObserver(draw).observe(can);
let waiting=false;
async function update(){
 if(paused||waiting)return;waiting=true;
 try{
 let live=null;
 if(window.STANDALONE)live=window.feed?.();
 else{const response=await fetch('/api/v1/dashboard',{cache:'no-store',signal:AbortSignal.timeout(4800)});if(!response.ok)throw Error('API');live=await response.json()}
 lastLive=live;
 }catch{lastLive=null}
 waiting=false;if(paused)return;
 let s=lastLive?.status;online=!!(s?.consumer_connected&&s?.buffer_hours>=25&&lastLive?.history?.length);
 if(online)h=lastLive.history;else{h=demo.slice(pos-49,pos);pos=pos>=demo.length?50:pos+1}
 $('badge').textContent=online?'Mô phỏng trực tuyến':s?.consumer_connected?'Đang nạp '+s.buffer_hours+'/25 giờ':'Phát lại UCI';
 $('status').className=online?'live':s?.consumer_connected?'':'demo';
 $('source').textContent=online?'Nhận dữ liệu từ Beijing Observation Simulator qua '+s.transport+'.':'Đang phát lại mẫu UCI tháng 2/2017 với dự báo đã tính sẵn. Hệ thống tự chuyển khi luồng mô phỏng đủ 25 mốc giờ.';
 $('session').textContent=s?.source_session_id?'Phiên '+String(s.source_session_id).slice(0,10)+' · Bản tin '+s.last_sequence+' · '+s.buffer_hours+' mốc giờ.':'Chưa nhận được phiên mô phỏng.';
 $('foot').textContent=online?'Beijing Observation Simulator':'Mẫu UCI · Tháng 2/2017';
 $('ready').textContent='· '+h.at(-1).pred.filter(x=>x!=null).length+'/12 trạm có dự báo · '+meta.selected;
 $('notice').hidden=online||!s?.consumer_connected;
 $('notice').textContent='Đang phát mẫu UCI trong lúc tích lũy dữ liệu trực tuyến. Hệ thống sẽ tự chuyển sau khi đủ 25 mốc giờ.';
 render()
}
h=demo.slice(pos-49,pos);render();update();setInterval(update,3000);
