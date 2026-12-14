const $=id=>document.getElementById(id), names=['植物指数','窗户','家具','地板','墙壁','窗帘'], colors=['#24be58','#199ade','#ed9432','#ac82ef','#65c3bb','#ef6686']
const groups=[[17],[8],[7,10,15,19,23,24,30,31,33,35,44,62,64,69,75],[3],[0],[18]]
let rows=[],busy=false,summary=false,current,session,serial=0
const pct=n=>n.toFixed(2)+'%', msg=s=>$('msg').textContent=s
$('help').onclick=()=>document.querySelector('dialog').showModal()
$('close').onclick=()=>document.querySelector('dialog').close()
function add(list){
 if(busy)return
 let skipped=0
 for(const f of list){
 if(!/\.(png|jpe?g|webp)$/i.test(f.name)||rows.some(r=>r.f.name===f.name&&r.f.size===f.size&&r.f.lastModified===f.lastModified)){skipped++;continue}
 rows.push({f,num:++serial,id:f.name.replace(/\.[^.]+$/,'').split('_')[0].trim(),url:URL.createObjectURL(f)})}
 summary=false;msg(skipped?'跳过 '+skipped+' 个重复或不支持的文件':'');render()
}
for(const [a,b] of [['pick','files'],['dir','folder']]){
 $(a).onclick=()=>$(b).click();$(b).onchange=e=>{add(e.target.files);e.target.value=''}
}
document.ondragover=e=>e.preventDefault()
document.ondrop=e=>{e.preventDefault();add(e.dataTransfer.files)}
function release(r){URL.revokeObjectURL(r.url);if(r.overlay)URL.revokeObjectURL(r.overlay);if(current===r){current=null;$('preview').hidden=true;$('result').removeAttribute('src')}}
$('clear').onclick=()=>{if(confirm('清空本次导入和结果？')){rows.forEach(release);rows=[];render();msg('')}}
function aggregate(){
 let map=new Map()
 for(const r of rows){
 if(!map.has(r.id))map.set(r.id,{id:r.id,n:0,total:0,sum:names.map(()=>0)})
 let g=map.get(r.id);g.total++
 if(r.v){g.n++;r.v.forEach((x,i)=>g.sum[i]+=x)}
 }
 return [...map.values()].map(g=>({...g,v:g.n?g.sum.map(x=>x/g.n):null}))
}
function show(r){
 $('download').href=r.overlay;$('download').download=r.num+'.jpg';current=r;$('preview').hidden=false;$('result').src=r.overlay;$('title').textContent=r.num+' · '+r.f.name;$('toggle').textContent='查看原图'
 $('metrics').innerHTML=names.map((n,i)=>'<div><span style="color:'+colors[i]+'">■　</span>'+n+'<b>'+pct(r.v[i])+'</b></div>').join('')
}
$('toggle').onclick=()=>{let original=$('result').src===current.overlay;$('result').src=original?current.url:current.overlay;$('toggle').textContent=original?'查看叠加图':'查看原图'}
$('photos').onclick=()=>{summary=false;render()}
$('people').onclick=()=>{summary=true;render()}
function controls(){
 let bad=rows.some(r=>!r.id),done=rows.filter(r=>r.v).length
 $('count').textContent='照片队列　'+done+' / '+rows.length
 $('run').disabled=busy||bad||done===rows.length;$('save').disabled=busy||bad||!rows.length
 $('clear').disabled=busy||!rows.length;$('people').disabled=bad;$('pick').disabled=$('dir').disabled=busy
}
function render(){
 controls();$('empty').hidden=!!rows.length
 $('people').classList.toggle('active',summary);$('photos').classList.toggle('active',!summary)
 let head=document.querySelector('thead');head.innerHTML='<tr>'+(summary?['个人编号','成功 / 总数']:['照片','个人编号','状态']).concat(names,summary?[]:['操作']).map(n=>'<th>'+n+'</th>').join('')+'</tr>'
 let body=document.querySelector('tbody');body.replaceChildren()
 for(let r of summary?aggregate():rows){
 let tr=body.insertRow(),cell=t=>{let td=tr.insertCell();td.textContent=t;return td}
 if(summary){cell(r.id);cell(r.n+' / '+r.total)}
 else{
 cell(r.num+' · '+r.f.name)
 let input=document.createElement('input');input.value=r.id;input.disabled=busy;input.placeholder='必填编号';input.required=true;input.oninput=()=>{r.id=input.value.trim();controls()};cell('').append(input)
 let status=cell(r.v?'':r.error||'待分析')
 if(r.v){let btn=document.createElement('button');btn.textContent='查看图';btn.onclick=()=>{show(r);$('preview').scrollIntoView({block:'center'})};status.append(btn)}
 }
 names.forEach((_,i)=>cell(r.v?pct(r.v[i]):'—'))
 if(!summary){let b=document.createElement('button');b.disabled=busy;b.textContent='移除';b.onclick=()=>{release(r);rows=rows.filter(x=>x!==r);render()};cell('').append(b)}
 }
}
function canvas(w,h){let c=document.createElement('canvas');c.width=w;c.height=h;return c.getContext('2d')}
async function infer(r){
 let image=await createImageBitmap(r.f)
 let c=canvas(512,512),s=Math.min(1,1280/Math.max(image.width,image.height)),out=canvas(Math.max(1,Math.round(image.width*s)),Math.max(1,Math.round(image.height*s)))
 let {width:w,height:h}=out.canvas
 out.drawImage(image,0,0,w,h);c.drawImage(image,0,0,512,512);image.close()
 let pixels=c.getImageData(0,0,512,512).data,N=512*512,data=new Float32Array(N*3)
 for(let k=0;k<3;k++)for(let i=0;i<N;i++)data[k*N+i]=(pixels[i*4+k]/255-[.485,.456,.406][k])/[.229,.224,.225][k]
 let logits=(await session.run({[session.inputNames[0]]:new ort.Tensor('float32',data,[1,3,512,512])}))[session.outputNames[0]]
 if(logits.dims.join()!=='1,150,128,128')throw Error(logits.dims.join())
 let mask=canvas(128,128),counts=names.map(()=>0),M=128*128,values=logits.data
 for(let i=0;i<M;i++){
 let best=0
 for(let j=1;j<150;j++)if(values[j*M+i]>values[best*M+i])best=j
 let k=groups.findIndex(a=>a.includes(best));if(k<0)continue
 counts[k]++;mask.fillStyle=colors[k];mask.fillRect(i%128,i>>7,1,1)
 }
 out.globalAlpha=.53;out.imageSmoothingEnabled=false;out.drawImage(mask.canvas,0,0,w,h)
 r.blob=await new Promise(ok=>out.canvas.toBlob(ok,'image/jpeg',.91));r.overlay=URL.createObjectURL(r.blob);r.v=counts.map(x=>100*x/M)
}
$('run').onclick=async()=>{
 busy=true;render();msg('正在本机加载模型…')
 try{
 ort.env.wasm.numThreads=1
 session??=await ort.InferenceSession.create('./model.onnx',{executionProviders:['wasm']})
 let pending=rows.filter(r=>!r.v)
 for(let [i,r] of pending.entries()){
 msg('正在分析 '+(i+1)+' / '+pending.length+'　'+r.f.name)
 await new Promise(ok=>setTimeout(ok,20))
 try{await infer(r);show(r)}catch(e){console.error(e);r.error='失败，可重试'}
 controls()
 }
 msg('分析结束，失败 '+rows.filter(r=>!r.v).length+' 张。仅成功照片参与汇总。')
 }catch(e){console.error(e);msg('模型加载失败，请通过本地启动器或网站打开，使用新版 Chrome 重试。')}
 finally{busy=false;render()}
}
function csv(lines){return fflate.strToU8('\uFEFF'+lines.map(row=>row.map(x=>'"'+String(x).replace(/^([\s]*[=+@-])/,"'$1").replaceAll('"','""')+'"').join(',')).join('\r\n'))}
$('save').onclick=async()=>{
 busy=true;render()
 try{
 let zip={'method.txt':fflate.strToU8('栖景 v1.0 / SegFormer-B0 ADE20K / 512x512 / 128x128 argmax / SHA256 3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2\n个人指标为同编号成功照片的百分比等权平均。请核查成功数及总数。\n'+JSON.stringify(Object.fromEntries(names.map((n,i)=>[n,groups[i]]))))},fields=names.map(n=>n+'(%)'),numbers=r=>r.v?r.v.map(n=>n.toFixed(6)):names.map(()=>'')
 zip['photos.csv']=csv([['编号','文件名','叠加图','状态',...fields],...rows.map(r=>[r.id,r.f.name,r.v?r.num+'.jpg':'',r.v?'成功':r.error||'待分析',...numbers(r)])])
 zip['people.csv']=csv([['编号','成功数','总数',...fields],...aggregate().map(g=>[g.id,g.n,g.total,...numbers(g)])])
 for(let r of rows)if(r.v)zip[r.num+'.jpg']=new Uint8Array(await r.blob.arrayBuffer())
 let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([fflate.zipSync(zip,{level:0})],{type:'application/zip'}));a.download='Yiwu-'+Date.now()+'.zip';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),60000)
 }catch(e){msg('导出失败，请减少批量大小');console.error(e)}finally{busy=false;render()}
}
render()
