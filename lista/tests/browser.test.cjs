const {test}=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const engine=require('../web/engine.js'),root=path.join(__dirname,'../web');
const config=JSON.parse(fs.readFileSync(path.join(root,'model.json'))),fixtures=JSON.parse(fs.readFileSync(path.join(root,'reference.json'))),bytes=fs.readFileSync(path.join(root,'model.bin'));
const buffer=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),model=engine.decodeModel(buffer,config);
test('exported model matches its recorded SHA-256 and architecture',()=>{
 assert.equal(require('node:crypto').createHash('sha256').update(bytes).digest('hex'),config.modelSha256);assert.equal(model.layers.length,6);assert.equal(config.n,100);assert.equal(config.observedLength,106);
 assert.throws(()=>engine.decodeModel(new ArrayBuffer(4),config),/size mismatch/);
});
test('JavaScript LISTA matches real PyTorch checkpoint predictions',()=>{
 for(const f of fixtures){const actual=engine.lista(Float32Array.from(f.y),model);assert.equal(actual.history.length,6);
 const maxError=Math.max(...actual.x.map((v,i)=>Math.abs(v-f.lista[i])));assert.ok(maxError<2e-5,'PyTorch parity max error: '+maxError);}
});
test('JavaScript ISTA matches shared Python helper and stopping iterations',()=>{
 for(const f of fixtures){const actual=engine.ista(f.y,config,f.sigma,1000,f.x);const maxError=Math.max(...actual.x.map((v,i)=>Math.abs(v-f.ista[i])));assert.ok(maxError<1e-9,'ISTA parity max error: '+maxError);assert.equal(actual.iterations,f.iterations);}
});
test('convolution and transpose satisfy the adjoint identity',()=>{
 const x=Array.from({length:100},(_,i)=>Math.sin(i*.7)),y=Array.from({length:106},(_,i)=>Math.cos(i*.3));
 const hx=engine.convolve(x,config.h),hty=engine.transpose(y,config.h,100);
 assert.ok(Math.abs(hx.reduce((s,v,i)=>s+v*y[i],0)-x.reduce((s,v,i)=>s+v*hty[i],0))<1e-12);
});
test('noise seeds are reproducible, zero noise equals blur, and silence stays silent',()=>{
 const x=fixtures[2].x;assert.deepEqual(engine.noiseSignal(x,config.h,.03,42),engine.noiseSignal(x,config.h,.03,42));assert.notDeepEqual(engine.noiseSignal(x,config.h,.03,42),engine.noiseSignal(x,config.h,.03,43));
 const clean=engine.noiseSignal(x,config.h,0,42),expected=engine.convolve(x,config.h);assert.ok(Math.max(...clean.map((v,i)=>Math.abs(v-expected[i])))<1e-7);
 assert.ok(engine.lista(new Float32Array(106),model).x.every(v=>v===0));assert.equal(engine.mse([1,-1],[1,-1]),0);
});
