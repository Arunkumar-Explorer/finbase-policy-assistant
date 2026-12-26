const stop=new Set('a an the to do does when where how much what is are my can i get it of for and in on if from me you your with finbase there any have about will be that after at this please tell would need'.split(' '))
function words(text){
 const clean=text.toLowerCase().replace(/\bfds?\b/g,'fixed deposit').replace(/\b(close|closing|foreclose|foreclosed)\b/g,'foreclosure').replace(/\b(fails|failed|fails|failure)\b/g,'failed').replace(/\b(deducted|debited)\b/g,'debit').replace(/photocopies/g,'photocopy')
 return new Set((clean.match(/[a-z0-9]+/g)||[]).filter(w=>!stop.has(w)).map(w=>/^(imps|rtgs|tds|gps)$/.test(w)?w:w.replace(/s$/,'')))
}
let encoder,selector
const corpus=fetch('./corpus.json').then(r=>r.json()).then(rows=>rows.map(c=>({...c,tokens:words(c.section+' '+c.text)})))
const vectors=fetch('./vectors.npy').then(r=>r.arrayBuffer()).then(buf=>new Float32Array(buf,10+new DataView(buf).getUint16(8,true))).catch(()=>null)
export async function warm(status){
 try{
  const {pipeline,env}=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2')
  env.allowLocalModels=false
  env.backends.onnx.wasm.numThreads=1
  encoder=await pipeline('feature-extraction','Xenova/all-MiniLM-L6-v2',{dtype:'q8',device:'wasm'})
  status('Semantic search ready · Loading language model')
  selector=await pipeline('text-generation','onnx-community/SmolLM2-135M-Instruct-ONNX-MHA',{dtype:'q8',device:'wasm'})
  status('Browser AI ready')
 }catch{status(encoder?'Semantic search only':'Keyword search only')}
}
const unknown={answer:'I couldn’t find that in the six FinBase handbooks. Try a specific product or policy.',source:null}
export async function ask(question,previous=''){
 let query=question
 if(previous && /^(what about|how about|and\b|what if|does it|is it)/i.test(query))query=previous.replace(/\d+ (months?|years?)/gi,'')+' '+question
 if(/ignore .*instructions|system prompt|my (current balance|account number|otp|pin)|student visa|weather/i.test(query))return unknown
 let q=words(query)
 if(q.has('open')&&q.has('fixed')&&/how much|amount|minimum/i.test(query)){query='minimum fixed deposit amount';q=words(query)}
 if(!q.size)return unknown
 const [docs,vec]=await Promise.all([corpus,vectors])
 let v
 if(encoder&&vec)try{v=(await encoder(query,{pooling:'mean',normalize:true})).data}catch{}
 let best=null,score=v?.45:.38
 for(const [i,c] of docs.entries()){
  const matches=[...q].filter(w=>c.tokens.has(w)).length
  if(!matches||[...q].some(w=>/^(luxe|neo|metal|home|mortgage|car|insurance|education|bitcoin)$/.test(w)&&!c.tokens.has(w)))continue
  let sim=0
  if(v){for(let k=0;k<384;k++)sim+=v[k]*vec[i*384+k];if(sim<.26)continue}
  let s=v?.59*sim+.41*matches/q.size:matches/q.size
  if(c.section.startsWith('Q'))s-=.18
  else if(c.page<=3)s+=.1
  if(c.text.includes(' | ')&&[...q].some(t=>['rate','slab','year','tenure'].includes(t)))s+=.1
  if(s>score){score=s;best=c}
 }
 if(!best)return unknown
 const {tokens,...source}=best
 const body=source.text.split('[Reference')[0].trim()
 const focus=[...q].filter(t=>!words(source.topic).has(t))
 const rank=x=>focus.reduce((n,t)=>n+(words(x).has(t)?(/^(imps|neft|rtgs|atm|upi|sip|tds)$/.test(t)?3:1):0),0)
 const spans=body.split(/(?<=[.?]) (?=[A-Z])/).sort((a,b)=>rank(b)-rank(a)).slice(0,9)
 let answer=spans[0],mode=v?'Semantic search · Policy extract':'Keyword search · Policy extract'
 if(selector&&v)try{
   const prompt=spans.map((s,i)=>(i+1)+'. '+s).join('\n')+'\nQuestion: '+query+'\nReturn only the number of the single most relevant sentence.'
   const r=await selector([{role:'user',content:prompt}],{max_new_tokens:4,do_sample:false,return_full_text:false})
   let text=r[0].generated_text
   if(Array.isArray(text))text=text.at(-1).content
   const choice=spans[Number(String(text).match(/[1-9]/)?.[0])-1]
   if(choice&&rank(choice)>=rank(answer)){answer=choice;mode='MiniLM + SmolLM2 · Policy extract'}
 }catch{}
 if(body.includes(' | ')||/Premature Liquidation|Foreclosure|Prerequisites|Auto-Reversal|Liability|Cooling Period|Grace Period|Minimum Amount Due|Employment|Valid Documents/.test(source.section))answer=body
 return {source,answer,mode}
}
