// Portable inference for the public mirror. The Render version uses Python.
window.STANDALONE=true;
(function(){
 const names=window.DATA.meta.stations;
 let model,ws,timer,session,seq=-1,events=[],last=0;
 function score(x){
  function tree(t){let n=t[0];while(Array.isArray(n))n=t[x[n[0]]<=n[1]?n[2]:n[3]];return n}
  let p=model.forests.map(f=>f.reduce((s,t)=>s+tree(t),0)/f.length);
  p.push(model.boost.reduce((s,t)=>s+tree(t),model.bias));
  let v=[...p,p[0]*.4+p[1]*.35+p[2]*.25,p.reduce((s,y,i)=>s+y*model.coef[i],model.intercept)];
  return Math.max(0,x[0]+v[model.index])
 }
 const avg=a=>a.includes(null)||!a.length?null:a.reduce((s,x)=>s+x,0)/a.length;
 function forecast(){
  const e=events.at(-1),d=new Date(Date.parse(e.time)+8*3600000);
  function get(i,j,k=0){for(let r=k;r<=k+3;r++){let y=events.at(-1-r)?.values[i][j];if(y!=null)return y}return null}
  const reg=[0,1].map(k=>avg(names.map((_,i)=>get(i,0,k)).filter(x=>x!=null))??0);
  return names.map((_,i)=>{
   let x=model.fields.map((_,j)=>get(i,j));
   const pm=Array.from({length:25},(_,k)=>get(i,0,k));
   if(e.values[i][0]==null||x.includes(null)||pm.includes(null)||[5,3,4,10].some(j=>get(i,j,1)==null))return null;
   for(let [v,n] of [[d.getUTCHours(),24],[(d.getUTCDay()+6)%7,7],[d.getUTCMonth(),12]])x.push(Math.sin(2*Math.PI*v/n),Math.cos(2*Math.PI*v/n));
   x.push(...[1,2,3,6,12,24].map(k=>pm[k]));
   for(let w of [3,6,12,24]){let a=pm.slice(1,w+1),m=avg(a);x.push(m,Math.sqrt(a.reduce((s,z)=>s+(z-m)**2,0)/(w-1)))}
   x.push(pm[0]-pm[1],pm[0]-pm[3],reg[0]-pm[0],reg[0]-reg[1],x[1]-pm[0],...[5,3,4,10].map(j=>x[j]-get(i,j,1)),...names.map((_,k)=>+(i===k)));
   return +score(x.map(Math.fround)).toFixed(4)
  })
 }
 function accept(e){
  if(!e.observations||!Array.isArray(e.observations)||!Number.isInteger(e.sequence)||!Number.isFinite(Date.parse(e.source_datetime)))return;
  if(e.session_id===session&&e.sequence<=seq)return;
  if(session!==e.session_id||e.sequence!==seq+1||Date.parse(e.source_datetime)-Date.parse(events.at(-1)?.time)!==3600000)events=[];
  seq=e.sequence;session=e.session_id;last=Date.now();
  let values=names.map(s=>{let o=e.observations.find(o=>o.station===s);return model.fields.map(k=>Number.isFinite(o?.[k])?o[k]:null)});
  events.push({time:new Date(Date.parse(e.source_datetime)+28800000).toISOString().slice(0,19)+'+08:00',values,pred:Array(12).fill(null)});
  if(events.length>76)events.shift();
  if(events.length>=25)events.at(-1).pred=forecast()
 }
 window.feed=()=>({history:events.slice(-49),status:{consumer_connected:Date.now()-last<25000&&ws?.readyState===1,buffer_hours:events.length,source_session_id:session,last_sequence:seq,transport:'WebSocket'}});
 function connect(){
  try{
   ws=new WebSocket('wss://beijing-observation-simulator.onrender.com/ws/v1/live');
   ws.onmessage=m=>{try{accept(JSON.parse(m.data))}catch{}};
   ws.onclose=()=>{clearInterval(timer);setTimeout(connect,6500)};
   const started=Date.now();
   timer=setInterval(()=>{if(Date.now()-Math.max(started,last)>55000)ws.close()},15000);
  }catch{setTimeout(connect,20000)}
 }
 fetch('/static/trees.json').then(r=>r.json()).then(m=>{model=m;connect()}).catch(()=>setTimeout(()=>location.reload(),120000))
})();
