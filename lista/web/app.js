'use strict';
const $=id=>document.getElementById(id);
let config=null,worker=null,ready=false,result=null,requestId=0,timeout=null,loadingId=0;
let spikes=[{x:7,y:1.25},{x:27,y:1.18},{x:32,y:1.55},{x:68,y:1.88},{x:88,y:1.2}];
const presets={classic:[[7,1.25],[27,1.18],[32,1.55],[68,1.88],[88,1.2]],mixed:[[10,1.6],[29,-1.4],[47,.9],[64,-1.8],[86,1.3]],close:[[38,1.7],[41,-1.5],[44,1.2]],single:[[49,1.8]],empty:[]};
const colors={grid:'#253340',text:'#7c92a1',source:'#b4d5d4',observed:'#8ba8bb',ista:'#edb270',lista:'#80cbbc'};
const truth=()=>{const x=Array(100).fill(0);spikes.forEach(p=>{x[p.x]=p.y;});return x;};
function plot(id,values,color,range=2.2,ghost=null){
  const canvas=$(id),ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height,left=40,right=14,top=15,bottom=27,pw=w-left-right,ph=h-top-bottom;
  ctx.clearRect(0,0,w,h);ctx.font='10px monospace';ctx.lineWidth=1;
  const xp=i=>left+i/(values.length-1)*pw,yp=v=>top+(range-v)/(range*2)*ph;
  for(const value of [-range,-range/2,0,range/2,range]){ctx.strokeStyle=colors.grid;ctx.beginPath();ctx.moveTo(left,yp(value));ctx.lineTo(w-right,yp(value));ctx.stroke();ctx.fillStyle=colors.text;ctx.fillText(value===0?'0':value.toFixed(1),3,yp(value)+3);}
  for(const i of [0,Math.round((values.length-1)/2),values.length-1]){ctx.fillStyle=colors.text;ctx.fillText(String(i),xp(i)-5,h-7);}
  function stems(data,stroke,alpha,width){ctx.globalAlpha=alpha;ctx.strokeStyle=stroke;ctx.fillStyle=stroke;ctx.lineWidth=width;data.forEach((value,i)=>{if(Math.abs(value)<.00001)return;const x=xp(i),y=yp(value);ctx.beginPath();ctx.moveTo(x,yp(0));ctx.lineTo(x,y);ctx.stroke();if(alpha===1){ctx.beginPath();ctx.arc(x,y,2.3,0,Math.PI*2);ctx.fill();}});ctx.globalAlpha=1;}
  if(ghost)stems(ghost,colors.source,.25,3);stems(values,color,1,1.6);
}
function drawSource(){const x=truth();plot('source',x,colors.source);$('source-energy').textContent=spikes.length+' active spikes';}
function clearResults(){requestId++;result=null;for(const id of ['ista-mse','lista-mse','ista-time','lista-time','ista-step-label','lista-step-label'])$(id).textContent='—';plot('observed',Array(106).fill(0),colors.observed,.6);plot('ista-plot',Array(100).fill(0),colors.ista);plot('lista-plot',Array(100).fill(0),colors.lista);$('ista-step').disabled=$('lista-step').disabled=true;}
function renderEditor(){
  $('spikes').replaceChildren();spikes.sort((a,b)=>a.x-b.x);
  spikes.forEach((spike,i)=>{const row=document.createElement('div');row.className='spike-row';
    for(const [key,label,min,max,step]of [['x','Position',0,99,1],['y','Amplitude',-2,2,.05]]){
      const input=document.createElement('input');input.type='number';input.value=spike[key];input.min=min;input.max=max;input.step=step;input.setAttribute('aria-label',`${label} of spike ${i+1}`);
      input.onchange=()=>{let value=Number(input.value);if(!Number.isFinite(value)){renderEditor();return;}value=Math.max(min,Math.min(max,value));if(key==='x')value=Math.round(value);if(key==='x'&&spikes.some(p=>p!==spike&&p.x===value)){$('status').textContent='Another spike already uses that position.';renderEditor();return;}spike[key]=value;edited();};row.append(input);
    }
    const remove=document.createElement('button');remove.textContent='×';remove.setAttribute('aria-label','Remove spike '+(i+1));remove.onclick=()=>{spikes.splice(spikes.indexOf(spike),1);edited();};row.append(remove);$('spikes').append(row);
  });$('spike-count').textContent=spikes.length+' / 10';$('add').disabled=spikes.length>=10;
}
function edited(){clearResults();drawSource();renderEditor();if(ready)run();}
async function initialize(){
  const id=++loadingId;ready=false;worker?.terminate();clearTimeout(timeout);$('rerun').disabled=true;$('retry').hidden=true;$('status').textContent='Loading the trained network…';
  try{
    const response=await fetch('model.json',{signal:AbortSignal.timeout(12000)});if(!response.ok)throw new Error('Model configuration could not load');const next=await response.json();if(id!==loadingId)return;config=next;
    worker=new Worker('worker.js');
    timeout=setTimeout(()=>fail('Model loading timed out. Retry to load the local model files.'),15000);
    worker.onmessage=({data})=>{
      if(id!==loadingId)return;
      if(data.type==='ready'){clearTimeout(timeout);ready=true;$('rerun').disabled=false;run();}
      else if(data.type==='error'){if(data.id!==undefined&&data.id!==requestId)return;fail(data.message);}
      else if(data.type==='result'&&data.id===requestId){clearTimeout(timeout);result=data;renderResult();$('rerun').disabled=false;$('status').textContent=Number($('noise').value)>.1?'Complete. Noise is above the configured training range.':'Complete. Both methods received the same observation.';}
    };
    worker.onerror=()=>fail('Local computation could not start. Retry to reload the model.');
    worker.postMessage({type:'init',config});
  }catch(error){if(id===loadingId)fail(error.message);}
}
function fail(message){clearTimeout(timeout);ready=false;worker?.terminate();worker=null;clearResults();$('status').textContent=message;$('retry').hidden=false;$('rerun').disabled=true;}
function run(){
  if(!ready)return;
  const seed=Number($('seed').value);if(!$('seed').validity.valid||!Number.isInteger(seed)||seed<0){$('status').textContent='Enter a whole-number seed from 0 to 4294967295.';return;}
  clearResults();const id=++requestId;$('status').textContent='Recovering locally…';$('rerun').disabled=true;
  clearTimeout(timeout);timeout=setTimeout(()=>fail('Computation took too long. Retry the model to continue.'),15000);
  worker.postMessage({type:'run',id,x:truth(),sigma:Number($('noise').value),seed,maxIterations:Number($('iterations').value)});
}
function renderResult(){
  const x=truth(),observedRange=Math.max(.6,...result.y.map(Math.abs))*1.05;
  plot('observed',result.y,colors.observed,observedRange);
  $('ista-step').disabled=$('lista-step').disabled=false;$('ista-step').max=result.ista.history.length-1;$('ista-step').value=result.ista.history.length-1;$('lista-step').value=6;
  $('ista-mse').textContent=result.istaMse.toFixed(5);$('lista-mse').textContent=result.listaMse.toFixed(5);
  $('ista-time').textContent=result.istaMs.toFixed(2)+' ms';$('lista-time').textContent=result.listaMs.toFixed(2)+' ms';
  $('ista-steps').textContent=`${result.ista.iterations} iterations · λ = ${result.ista.lambda.toFixed(4)}`;
  drawReconstructions();
}
function drawReconstructions(){if(!result)return;const i=result.ista.history[Number($('ista-step').value)],layer=Number($('lista-step').value),x=truth();
  plot('ista-plot',i.x,colors.ista,Math.max(2.2,...i.x.map(Math.abs)),x);plot('lista-plot',result.lista.history[layer-1],colors.lista,Math.max(2.2,...result.lista.history[layer-1].map(Math.abs)),x);
  $('ista-step-label').textContent=i.step+' / '+result.ista.iterations;$('lista-step-label').textContent=layer+' / 6';
}
$('source').onclick=event=>{const rect=$('source').getBoundingClientRect(),cx=(event.clientX-rect.left)/rect.width*900,cy=(event.clientY-rect.top)/rect.height*210;
  if(cx<40||cx>886||cy<15||cy>183)return;const x=Math.max(0,Math.min(99,Math.round((cx-40)/846*99))),y=Math.max(-2,Math.min(2,Math.round((2.2-(cy-15)/168*4.4)*20)/20));
  const existing=spikes.find(p=>Math.abs(p.x-x)<=1);if(existing)existing.y=y;else if(spikes.length<10)spikes.push({x,y});else{$('status').textContent='Ten spikes maximum. Edit or remove one first.';return;}edited();
};
$('preset').onchange=()=>{spikes=presets[$('preset').value].map(([x,y])=>({x,y}));edited();};
$('clear').onclick=()=>{spikes=[];$('preset').value='empty';edited();};
$('random').onclick=()=>{const positions=new Set();while(positions.size<7)positions.add(Math.floor(Math.random()*100));spikes=[...positions].map(x=>({x,y:Math.round((Math.random()*4-2)*20)/20}));edited();};
$('add').onclick=()=>{if(spikes.length>=10)return;const used=new Set(spikes.map(p=>p.x));let x=0;while(used.has(x))x++;spikes.push({x,y:1});edited();};
for(const id of ['noise','iterations'])$(id).oninput=()=>{$(id+'-value').textContent=id==='noise'?Number($(id).value).toFixed(2):$(id).value;clearResults();};
for(const id of ['noise','iterations','seed'])$(id).onchange=()=>{if(ready)run();};
$('rerun').onclick=run;$('retry').onclick=initialize;
$('ista-step').oninput=$('lista-step').oninput=drawReconstructions;
$('final').onclick=()=>{if(!result)return;$('ista-step').value=result.ista.history.length-1;$('lista-step').value=6;drawReconstructions();};
$('about').onclick=$('details').onclick=()=>$('info').showModal();$('close').onclick=()=>$('info').close();
drawSource();renderEditor();clearResults();initialize();
