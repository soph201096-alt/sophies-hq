// Client-only handwriting recognition. The model and runtime are downloaded,
// but the input stays in this worker. No inference API or credentials are used.
let modelPromise,RawImageClass,working=false;
async function loadModel(id){
 if(!modelPromise)modelPromise=(async()=>{
  const {pipeline,env,RawImage}=await import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2');
  env.allowLocalModels=false;
  env.backends.onnx.wasm.numThreads=1;
  RawImageClass=RawImage;
  return await pipeline('image-to-text','Xenova/trocr-small-handwritten',{
   quantized:true,
   progress_callback:progress=>{
    if(progress.status==='progress'&&Number.isFinite(progress.progress)){
     const percent=Math.max(0,Math.min(100,Math.round(progress.progress)));
     self.postMessage({id,kind:'progress',message:'Downloading handwriting recognition model… '+percent+'% of current file'});
    }else if(progress.status==='ready')self.postMessage({id,kind:'progress',message:'Recognition model ready…'});
   }
  });
 })().catch(error=>{modelPromise=null;throw error});
 return await modelPromise;
}
self.onmessage=async event=>{
 const {id,width,height,pixels}=event.data||{};
 if(working)return;working=true;
 try{
  if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||width>4096||height>4096||!(pixels instanceof ArrayBuffer)||pixels.byteLength!==width*height*4)throw Error('Invalid image');
  const model=await loadModel(id);
  self.postMessage({id,kind:'progress',message:'Recognising your handwriting…'});
  const image=new RawImageClass(new Uint8ClampedArray(pixels),width,height,4).rgb();
  const output=await model(image,{max_new_tokens:96});
  self.postMessage({id,kind:'result',text:typeof output?.[0]?.generated_text==='string'?output[0].generated_text:''});
 }catch(error){self.postMessage({id,kind:'error'})}
 finally{working=false}
};
