importScripts('engine.js');
let model;
self.onmessage=async({data})=>{
  try{
    if(data.type==='init'){
      const response=await fetch('model.bin',{signal:AbortSignal.timeout(12000)});if(!response.ok)throw new Error('Model unavailable');
      model=SignalEngine.decodeModel(await response.arrayBuffer(),data.config);self.postMessage({type:'ready'});return;
    }
    if(!model)throw new Error('Model not ready');
    const {x,sigma,seed,maxIterations,id}=data,y=SignalEngine.noiseSignal(x,model.config.h,sigma,seed);
    const startI=performance.now(),classical=SignalEngine.ista(y,model.config,sigma,maxIterations,x),istaMs=performance.now()-startI;
    const startL=performance.now(),learned=SignalEngine.lista(y,model),listaMs=performance.now()-startL;
    self.postMessage({type:'result',id,y:Array.from(y),ista:classical,lista:learned,istaMs,listaMs,istaMse:SignalEngine.mse(classical.x,x),listaMse:SignalEngine.mse(learned.x,x)});
  }catch(error){self.postMessage({type:'error',id:data.id,message:error.message});}
};
