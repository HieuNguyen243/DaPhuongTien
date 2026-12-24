export default function({parentElement, data, setTriggerValue}) {
 const root=parentElement.querySelector('#studio')
 const {clips,track:t,names,response}=data
 const s=root.state ||= {page:0,offset:0,q:'',tag:'',src:'',time:'',vol:0.72,method:'kdtree',k:5,l:20}
 const get=id=>clips.find(c=>c.id===id)
 const cur=get(t.id)
 const $=sel=>root.querySelector(sel)
 const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
 const fmt=v=>v>0&&v<1?v.toFixed(2)+' s':'00:'+String(Math.round(v)).padStart(2,'0')
 const bytes=v=>v.toLocaleString('vi-VN')+' B'
 const paths={
  logo:'M2 10v4m4-8v12M10 2v20m4-17v14m4-11v8m4-6v4',
  layers:'m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
  code:'m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16',
  upload:'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',
  filter:'M2 4h20l-8 9v6l-4 2v-8z', pin:'M20 10q0 5-8 12-8-7-8-12a8 8 0 0 1 16 0M15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  clock:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2',
  volume:'M3 9h4l5-4v14l-5-4H3zm13-1q4 4 0 8m3-11q6 7 0 14',
  mute:'M3 9h4l5-4v14l-5-4H3zm13 0 6 6m0-6-6 6',
  play:'M7 4 20 12 7 20Z',pause:'M6 5h4v14H6zM14 5h4v14h-4z',
  rain:'M6 15a4 4 0 0 1 0-8 6 6 0 0 1 11.6 1A4 4 0 0 1 18 16M10 14l-2 5m7-5-3 7',
  sea:'M2 7q3-3 7 0t7 0 6 0M2 12q3-3 7 0t7 0 6 0M2 17q3-3 7 0t7 0 6 0',
  car:'M3 17v-6l3-6h12l3 6v6H3Zm0-6h18M6 14h2m8 0h2M5 18v2m14-2v2',
  paw:'M7 15q5-9 10 0 6 8-5 5-11 3-5-5M5 10a1.6 2 0 1 1-3.2 0 1.6 2 0 1 1 3.2 0M11 6a1.6 2.4 0 1 1-3.2 0 1.6 2.4 0 1 1 3.2 0M17 6a1.6 2.4 0 1 1-3.2 0 1.6 2.4 0 1 1 3.2 0M22 10a1.6 2 0 1 1-3.2 0 1.6 2 0 1 1 3.2 0',
  down:'m6 9 6 6 6-6',left:'m15 6-6 6 6 6',right:'m9 6 6 6-6 6',close:'M5 5l14 14M19 5 5 19',
  menu:'M3 5h18M3 12h18M3 19h18',more:'M4 12h.2m7.8 0h.2m7.8 0h.2'
 }
 const ic=k=>`<svg width="20" height="20" viewBox="0 0 24 24" stroke="currentColor" stroke-width="${k=='more'?3.6:1.8}" stroke-linecap="round" stroke-linejoin="round" fill="${['play','pause'].includes(k)?'currentColor':'none'}"><path d="${paths[k]}"/></svg>`
 const categories=names.map((name,i)=>[i,name])
 const symbol=i=>['logo','car','logo','paw','paw','logo','car','logo','logo','car','logo','rain','sea','car','logo'][i]
 const nav=['Thư viện','Tìm tương tự','Mã hóa','Phân tích']
 const titles=['Thư viện âm thanh','Tìm âm thanh tương tự','Mã hóa và giải mã','Phân tích tín hiệu']
 const subtitles=[`${clips.length} bản ghi môi trường <span>· Nghe, duyệt và tìm âm thanh tương tự</span>`,'Nghe lần lượt bản gốc và từng kết quả để so sánh.','Dữ liệu PCM16, DPCM và Huffman của bản ghi đang chọn.','Theo dõi tín hiệu từ dạng sóng gốc đến 13 hệ số MFCC.']
 const audio=root.audio ||= new Audio()
 const preview=root.preview ||= new Audio()
 function stopPreview(){
   preview.pause()
   updatePreview()
 }
 function updatePreview(){
   const line=$('.match.selected')
   if(!line||line.dataset.id!==s.previewId)return
   const active=!preview.paused
   line.classList.toggle('playing',active)
   const playButton=line.querySelector('.circle')
   playButton.innerHTML=ic(active?'pause':'play')
   playButton.setAttribute('aria-pressed',String(active))
   const pos=preview.currentTime
   const progress=preview.duration?pos/preview.duration:0
   line.querySelector('input').value=progress*1000
   line.querySelector('output').textContent=pos.toFixed(2)+' / '+line.dataset.seconds+' s'
   line.querySelectorAll('i').forEach((bar,i)=>bar.classList.toggle('played',i<progress*88))
 }
 function choosePreview(line){
   if(s.previewId===line.dataset.id)return
   stopPreview()
   const old=$('.match.selected')
   if(old){
    old.classList.remove('selected')
    old.querySelector('input').value=0
    old.querySelector('output').textContent='0.00 / '+old.dataset.seconds+' s'
    old.querySelectorAll('i').forEach(bar=>bar.classList.remove('played'))
   }
   s.previewId=line.dataset.id
   line.classList.add('selected')
   preview.src='data:audio/wav;base64,'+s.results.matches[line.dataset.index].wav
   updatePreview()
 }
 function listen(line){
   choosePreview(line)
   if(!preview.paused){stopPreview();return}
   audio.pause()
   preview.play().catch(()=>$('#notice').textContent='Không phát được bản ghi này.')
 }
 function clearResults(){
   stopPreview()
   s.previewId=null
   preview.removeAttribute('src')
   preview.load()
   s.results=null
 }
 preview.onplay=preview.onpause=preview.ontimeupdate=preview.onended=updatePreview
 preview.volume=s.vol
 function send(action,extra={}){
   if(s.pending)return
   s.pending={action,token:crypto.randomUUID(),id:t.id,...extra}
   $('#notice').textContent=action=='search'?'Đang so sánh các chuỗi MFCC bằng DTW…':'Đang xử lý…'
   setTriggerValue('action',s.pending)
 }
 if(s.results && (s.results.query!==t.id||s.results.matches.some(m=>!get(m.id)||!m.wav)))clearResults()
 const done=s.pending && s.pending.token===data.token?s.pending:null
 if(done){
   s.pending=null
   if(!response.error){
    if(done.action=='search')s.results={...response,query:done.id}
    if(done.action=='upload'||done.action=='delete')Object.assign(s,{page:0,q:'',time:'',src:'',tag:'',offset:0,results:null})
   }
 }
 if(s.loaded!==t.id){
   stopPreview()
   s.stage=0
   audio.pause()
   audio.src='data:audio/wav;base64,'+t.wav
   s.loaded=t.id
   s.wave=peaks(t.wav,168)
 }
 function peaks(wav,n){
   const pcm=new Int16Array(Uint8Array.from(atob(wav),v=>v.charCodeAt(0)).buffer,44)
   return Array.from({length:n},(_,i)=>{
    const part=pcm.subarray(Math.floor(i*pcm.length/n),Math.floor((i+1)*pcm.length/n))
    return Math.max(0,...Array.from(part,Math.abs))
   })
 }
 const play=()=>{stopPreview();return audio.play().catch(()=>$('#notice').textContent='Nhấn nút phát để nghe bản ghi.')}
 const options=(items,v)=>items.map(([key,label])=>`<option value="${key}" ${String(key)==String(v)?'selected':''}>${esc(label)}</option>`).join('')
 function select(key,items,icon,label){
   return `<label class="field">${ic(icon)}<select aria-label="${label}" data-key="${key}">${options(items,s[key])}</select>${ic('down')}</label>`
 }
 function player(){
   return `<section class="player">
     <div class="cover" style="background-position:${cur.tag%5*25}% ${Math.floor(cur.tag/5)*50}%"></div>
     <div class="meta"><small>${ic(symbol(cur.tag))} ${s.page===1?'Bản gốc · '+esc(cur.id.split('/').pop()):names[cur.tag]}</small><h2 title="${esc(cur.name)}">${esc(cur.name)}</h2>
     <div id="timer"></div></div>
     <div class="volume"><button data-do="mute" aria-label="Tắt hoặc bật tiếng">${ic(s.vol?'volume':'mute')}</button><input aria-label="Âm lượng" type="range" min="0" max="1" step=".01" value="${s.vol}"><button data-do="more" aria-label="Tùy chọn">${ic('more')}</button></div>
     <div class="transport"><button class="circle primary" data-do="play" aria-label="Phát hoặc tạm dừng"></button>
     <div class="wave" role="slider" tabindex="0" aria-label="Vị trí phát" aria-valuemin="0" aria-valuemax="100">${s.wave.map(v=>`<i style="height:${Math.max(6,100*v/Math.max(1,...s.wave))}%"></i>`).join('')}</div></div></section>`
 }
 function draw(){
  root.plots?.disconnect()
  root.syncFrame=null
  root.innerHTML=`<header><div class="wrap bar"><div class="brand">${ic('logo')}Âm Sắc</div>
    <nav>${[0,1,3,2].map(i=>`<button data-page="${i}" class="${s.page==i?'active':''}">${ic(['layers','search','code','logo'][i])}${nav[i]}</button>`).join('')}</nav>
    <button class="primary upload" data-do="upload">${ic('upload')} Tải tệp lên</button>
    <button data-do="more" class="mobile" aria-label="Tùy chọn bản ghi">${ic('menu')}</button></div></header>
    <main class="wrap"><h1>${titles[s.page]}</h1><p>${subtitles[s.page]}</p>
    <button class="primary mobile" data-do="upload">${ic('upload')} Tải tệp lên</button>
    ${player()}<div id="notice" role="status"></div>
    <div id="panel"></div></main><dialog></dialog>`
  if(s.page===0){
    $('#panel').innerHTML=`<div class="filters">
    <label class="field">${ic('search')}<input type="search" value="${esc(s.q)}" placeholder="Tìm kiếm trong ${clips.length} âm thanh…" aria-label="Tìm bản ghi"></label>
    ${select('tag',[['','Tất cả danh mục'],...categories],'filter','Danh mục')}
    ${select('src',[['','Tất cả nguồn'],...['UrbanSound8K','ESC50','Tải lên'].map(g=>[g,g])],'pin','Nguồn')}
    ${select('time',[['','Mọi thời lượng'],['short','Dưới 2 giây'],['mid','2 – 4 giây'],['long','Trên 4 giây']],'clock','Thời lượng')}</div><div id="list"></div>`
    list()
  } else if(s.page===1) searchPanel()
  else if(s.page===2) codecPanel()
  else if(s.page===3){
    if(t.analysis) showAnalysis(root,t,s,audio,ic,table)
    else if(!response.error || !done) send("analyze")
  }
  sync()
 }
 function sync(){
   if(!$('#timer'))return
   $('#timer').textContent=fmt(Math.floor(audio.currentTime))+' / '+fmt(t.n/16000)
   root.syncFrame?.()
   const f=audio.currentTime*16000/t.n
   $('.wave').setAttribute('aria-valuenow',Math.round(f*100))
   root.querySelectorAll('.wave i').forEach((v,i)=>v.classList.toggle('past',i<s.wave.length*f))
   root.querySelectorAll('[data-do=play],.current .circle').forEach(b=>b.innerHTML=ic(audio.paused?'play':'pause'))
   if($('.compare'))$('.compare').innerHTML=ic(audio.paused?'play':'pause')+(audio.paused?'Nghe bản gốc':'Tạm dừng bản gốc')
   $('input[type=range]').style.setProperty('--v',s.vol*100+'%')
 }
 function row(c,i){
   return `<div class="line ${c.id===t.id?'current':''}" data-id="${c.id}">
   <span>${i+1}</span><button class="name" data-do="pick" title="${esc(c.id)}">${ic(symbol(c.tag))}<div>${esc(c.name)}<small>${esc(c.id.split('/').pop().slice(0,24))}</small></div></button>
   <div class="category"><span>${ic(symbol(c.tag))} ${names[c.tag]}</span></div>
   <span>${fmt(c.sec)}</span><button class="circle" data-do="listen" aria-label="Nghe ${esc(c.name)}">${ic(c.id===t.id&&!audio.paused?'pause':'play')}</button>
   <button class="similar" data-do="find">${ic('search')} Tìm tương tự</button></div>`
 }
 const head=`<div class="line labels"><span>#</span><span>Tên âm thanh</span><span class="category">Danh mục</span><span>Thời lượng</span><span>Nghe</span><span>Tìm tương tự</span></div>`
 function list(){
   const clean=x=>x.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'').replaceAll('đ','d')
   const filtered=clips.filter(c=>(!s.tag||String(c.tag)===s.tag)&&(!s.src||s.src==c.source)&&(!s.time||(s.time=='short'?c.sec<2:s.time=='mid'?c.sec>=2&&c.sec<=4:c.sec>4))&&clean(c.name+' '+c.id).includes(clean(s.q.trim())))
   const n=filtered.length,o=s.offset
   $('#list').innerHTML=n?head+filtered.slice(o,o+10).map((c,i)=>row(c,i+o)).join('')+
   `<footer>${o+1}–${Math.min(o+10,n)} trong ${n} bản ghi<button data-do="prev" aria-label="Trang trước" ${!o?'disabled':''}>${ic('left')}</button><button data-do="next" aria-label="Trang sau" ${o+10>=n?'disabled':''}>${ic('right')}</button></footer>`:
   '<p>Không có bản ghi phù hợp.</p><button class="field" data-do="reset">Xóa bộ lọc</button>'
 }
 function searchPanel(){
  const items=a=>a.map(v=>[v,String(v)])
  $('#panel').innerHTML=`<div class="filters settings">
   <div>Phương pháp${select('method',[['kdtree','Cây k-d + DTW'],['brute_force','Euclid + DTW'],['full_dtw','Full-DTW']],'layers','Phương pháp')}</div>
   <div>Số kết quả (K)${select('k',items([3,5,10,20]),'filter','Số kết quả')}</div>
   <div>Ứng viên (L)${select('l',s.method=='full_dtw'?[[s.l,'Toàn kho']]:items([20,50,100,200]),'layers','Số ứng viên')}</div>
   <button class="primary" data-do="search">${ic('search')} Tìm tương tự</button></div>
   ${s.method=='full_dtw'?'<p>Full-DTW so sánh với toàn bộ thư viện và có thể mất vài phút.</p>':''}
   ${s.results?`<section class="matches">
    <div class="resultbar"><div><h3>${s.results.matches.length} kết quả tương tự</h3>
    <small>${s.results.calls} lần tính DTW · ${(s.results.ms/1000).toFixed(2)} giây</small></div>
    <button class="compare" data-do="play"></button></div>
    <div class="match captions"><span>#</span><span>Bản ghi</span><span>Nghe thử</span><span>Điểm DTW ↓</span></div>
    ${s.results.matches.map(matchRow).join('')}
    <p>Điểm DTW càng thấp, âm thanh càng gần bản gốc.</p></section>`:'<p>Bản ghi đang chọn được loại khỏi danh sách kết quả.</p>'}`
  updatePreview()
 }
 function matchRow(m,i){
   const c=get(m.id)
   const label=esc(c.name)
   const duration=c.sec.toFixed(2)
   const bars=peaks(m.wav,88)
   const maximum=Math.max(1,...bars)
   return `<div class="match ${s.previewId===m.id?'selected':''}" data-index="${i}" data-id="${m.id}" data-seconds="${duration}">
    <span class="rank">${String(i+1).padStart(2,'0')}</span>
    <button class="name" data-do="preview" title="Nghe ${label}">
      <span class="cover" style="background-position:${c.tag%5*25}% ${Math.floor(c.tag/5)*50}%"></span>
      <div>${label}<small>${esc(c.id.split('/').pop())}</small></div>
    </button>
    <div class="inline-player">
      <button class="circle" data-do="preview" aria-label="Nghe kết quả ${i+1} · ${label}" aria-pressed="false">${ic('play')}</button>
      <div class="timeline">${bars.map(v=>`<i style="height:${Math.max(7,v*100/maximum)}%"></i>`).join('')}
        <input type="range" min="0" max="1000" value="0" aria-label="Tua kết quả ${i+1} · ${label}">
      </div>
      <output>0.00 / ${duration} s</output>
    </div>
    <span class="score">${m.distance.toFixed(4)}</span>
   </div>`
 }
 function table(headers,rows){
  return `<div class="scroll"><table><thead><tr>${headers.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(x=>`<td>${esc(x)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
 }
 function codecPanel(){
   const raw=t.n*2+16
   $('#panel').innerHTML=`<h3>${t.mode?'DPCM + Huffman':'PCM16 dự phòng'}</h3>
    <p>Mono · 16 kHz · ${t.n} mẫu · ${t.exact?'Khôi phục chính xác':'Sai lệch dữ liệu'}</p>
    ${table(['PCM có header','DPCM + Huffman','Tệp lưu','Tiết kiệm'],[[bytes(raw),t.n>1?bytes(26+t.symbols*8+Math.ceil(t.bits/8)):'—',bytes(t.size),((1-t.size/raw)*100).toFixed(2)+'%']])}
    <p>Mẫu đầu <b>${t.first}</b> · Sai phân đầu tiên <b>${t.diffs.join(', ')||'—'}</b></p>
    <div class="actions"><button class="primary" data-do="dph">Tải DPH</button><button class="field" data-do="wav">Tải WAV đã giải mã</button></div>
    <h3>Bảng mã Huffman</h3><p>${t.symbols} ký hiệu · ${t.bits} bit hợp lệ · Hiển thị ${t.table.length} ký hiệu thường gặp nhất.</p>
    ${table(['Sai phân','Tần suất','Mã bit'],t.table)}`
 }
 function modal(action){
  const dialog=$('dialog')
  let html=''
  if(action=='upload')html=`<h2>Tải tệp lên</h2><p>WAV PCM hoặc DPH · Tối đa 5 giây, 16 MB</p><input type="file" accept=".wav,.dph" required>
   <label>Tên bản ghi<input class="field" name="name" maxlength="80" required></label>
   <label>Loại âm thanh<select class="field" name="tag">${options(categories,11)}</select></label><button class="primary">Thêm vào thư viện</button>`
  if(action=='more')html=`<h2>${esc(cur.name)}</h2><p>${esc(cur.id)} · ${cur.source}</p><button class="primary" type="button" data-do="find">Tìm tương tự</button>
  <button class="field" type="button" data-do="wav">Tải WAV</button><button class="field" type="button" data-do="dph">Tải DPH</button>
  ${cur.source==='Tải lên'?`<input aria-label="Tên mới" class="field" maxlength="80" required name="name" value="${esc(cur.name)}"><button class="field">Đổi tên</button><button type="button" data-do="delete" class="danger">Xóa bản ghi</button>`:''}`
  if(action=='delete')html=`<h2>Xóa bản ghi?</h2><p>Tệp “${esc(cur.name)}” sẽ bị xóa khỏi thư viện tải lên.</p><button class="primary">Xác nhận xóa</button>`
  dialog.innerHTML=`<button class="close" aria-label="Đóng" data-do="close">${ic('close')}</button><form>${html}</form>`
  if(!dialog.open)dialog.showModal()
  const file=$('input[type=file]')
  if(file)file.onchange=()=>{if(file.files.length)$('[name=name]').value=file.files[0].name.replace(/\.[^.]+$/,'').slice(0,80)}
  $('form').onsubmit=e=>{
    e.preventDefault()
    const name=$('[name=name]')?.value
    if(file){
      if(file.files[0].size>16000000){file.setCustomValidity('Tệp vượt quá 16 MB');file.reportValidity();file.oninput=()=>file.setCustomValidity('');return}
      const tag=$('[name=tag]').value
      const reader=new FileReader()
      reader.onload=()=>send('upload',{name,tag,file:reader.result.split(',')[1]})
      reader.readAsDataURL(file.files[0])
    }else send(action=='delete'?'delete':'rename',{name})
    dialog.close()
  }
 }
 root.onclick=e=>{
   const b=e.target.closest('button')
   if(s.pending)return
   if(e.target.closest('.wave')){const box=$('.wave').getBoundingClientRect(); audio.currentTime=(e.clientX-box.left)/box.width*t.n/16000;return}
   if(!b)return
   const id=b.closest('[data-id]')?.dataset.id||t.id
   const a=b.dataset.do
   if(a==='preview'){listen(b.closest('.match'));return}
   if(b.dataset.page!==undefined){s.page=Number(b.dataset.page);stopPreview();draw();return}
   if(a==='close')$('dialog').close()
   if(['upload','more','delete'].includes(a)){stopPreview();modal(a)}
   if(a=='play'||a=='listen'&&id===t.id)audio.paused?play():audio.pause()
   if(a=='mute'){s.vol=s.vol?0:0.72; audio.volume=preview.volume=s.vol;draw()}
   if(a=='find'||a=='search'){
    $('dialog').close()
    audio.pause();clearResults();s.page=1;draw()
    send('search',{id,method:s.method,k:s.k,l:s.l})
   }
   if(['pick','listen'].includes(a)&&id!==t.id){
    clearResults()
    send(a,{id})
   }
   if(a=='prev'||a=='next'){s.offset+=a=='next'?10:-10;list()}
   if(a=='reset'){Object.assign(s,{q:'',tag:'',src:'',time:'',offset:0});draw()}
   if(a==='wav'||a==='dph'){
    const link=document.createElement('a')
    link.download=cur.id.split('/').pop()+'.'+a
    link.href='data:application/octet-stream;base64,'+t[a]
    link.click()
   }
 }
 root.onkeydown=e=>{
   if(e.target.closest('.wave')&&['ArrowRight','ArrowLeft'].includes(e.key)){
    e.preventDefault();audio.currentTime=Math.max(0,Math.min(t.n/16000,audio.currentTime+(e.key==='ArrowRight'?.25:-.25)))
   }
 }
 root.oninput=e=>{
  if(e.target.closest('.timeline')){
    const line=e.target.closest('.match')
    const ratio=Number(e.target.value)/1000
    choosePreview(line)
    preview.currentTime=ratio*Number(line.dataset.seconds)
    updatePreview()
    return
  }
  if(e.target.type=='search'){s.q=e.target.value;s.offset=0;list()}
  if(e.target.closest('.volume')&&e.target.type=='range'){s.vol=Number(e.target.value);audio.volume=preview.volume=s.vol;sync();$('[data-do=mute]').innerHTML=ic(s.vol?'volume':'mute')}
 }
 root.onchange=e=>{
   const k=e.target.dataset.key
   if(!k)return
   s[k]=e.target.value
   if(s.page===0){s.offset=0;list()}
   else{clearResults();searchPanel()}
 }
 audio.volume=s.vol
 audio.onplay=audio.onpause=audio.ontimeupdate=sync
 draw()
 if(done){
    if(response.error)$('#notice').textContent=response.error
    else if(done.action=='listen')play()
 }
}
