(function(root){
  'use strict';
  function decodeModel(buffer,config){
    if(buffer.byteLength!==4*config.layers*(config.n*config.observedLength+config.n*config.n+1))throw new Error('Model size mismatch');
    const view=new DataView(buffer),weights=new Float32Array(buffer.byteLength/4);
    for(let i=0;i<weights.length;i++)weights[i]=view.getFloat32(i*4,true);
    let offset=0;const layers=[];
    for(let i=0;i<config.layers;i++){
      const B=weights.subarray(offset,offset+=config.n*config.observedLength),S=weights.subarray(offset,offset+=config.n*config.n),threshold=weights[offset++];
      layers.push({B,S,threshold});
    }return {config,layers};
  }
  const soft=(value,threshold)=>Math.sign(value)*Math.max(Math.abs(value)-Math.abs(threshold),0);
  function convolve(x,h){const result=new Float64Array(x.length+h.length-1);for(let i=0;i<x.length;i++)for(let k=0;k<h.length;k++)result[i+k]+=x[i]*h[k];return result;}
  function transpose(y,h,n){const result=new Float64Array(n);for(let i=0;i<n;i++)for(let k=0;k<h.length;k++)result[i]+=h[k]*y[i+k];return result;}
  function lista(y,model){
    const n=model.config.n,ny=model.config.observedLength,history=[];let x=new Float32Array(n);
    for(const layer of model.layers){
      const next=new Float32Array(n);
      for(let i=0;i<n;i++){
        let sy=0,by=0;for(let j=0;j<n;j++)sy+=layer.S[i*n+j]*x[j];for(let j=0;j<ny;j++)by+=layer.B[i*ny+j]*y[j];
        const z=Math.fround(Math.fround(sy)+Math.fround(by));next[i]=soft(z,layer.threshold);
      }x=next;history.push(Array.from(x));
    }return {x:Array.from(x),history};
  }
  const mse=(a,b)=>a.reduce((sum,value,i)=>sum+(value-b[i])**2,0)/a.length;
  function ista(y,config,sigma,maxIterations=1000,truth=null){
    const n=config.n,h=config.h,alpha=config.alpha,lambda=sigma*Math.sqrt(2*Math.log(Math.max(2,n))),threshold=lambda/(2*alpha);
    let x=new Float64Array(n),iterations=0;const history=[],errors=[];
    for(let k=0;k<maxIterations;k++){
      const predicted=convolve(x,h),residual=Float64Array.from(y,(v,i)=>v-predicted[i]),gradient=transpose(residual,h,n),next=new Float64Array(n);let delta=0;
      for(let i=0;i<n;i++){next[i]=soft(x[i]+gradient[i]/alpha,threshold);delta=Math.max(delta,Math.abs(next[i]-x[i]));}
      x=next;iterations=k+1;
      if(k===0||(k+1)%25===0||delta<1e-5||k===maxIterations-1){history.push({step:k+1,x:Array.from(x)});if(truth)errors.push([k+1,mse(Array.from(x),truth)]);}
      if(delta<1e-5)break;
    }return {x:Array.from(x),iterations,lambda,history,errors};
  }
  function noiseSignal(x,h,sigma,seed){
    let state=seed>>>0;const uniform=()=>{state=(state+0x6D2B79F5)>>>0;let t=state;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};
    return Float32Array.from(convolve(x,h),value=>value+sigma*Math.sqrt(-2*Math.log(Math.max(1e-12,uniform())))*Math.cos(2*Math.PI*uniform()));
  }
  const api={decodeModel,soft,convolve,transpose,lista,ista,mse,noiseSignal};
  if(typeof module!=='undefined')module.exports=api;else root.SignalEngine=api;
})(typeof self==='undefined'?globalThis:self);
