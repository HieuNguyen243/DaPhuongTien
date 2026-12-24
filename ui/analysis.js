function showAnalysis(root,t,s,audio,ic,table){
 const a=t.analysis, src=a.source
 const $=q=>root.querySelector(q)
 const ms=x=>+(x*1000/a.rate).toFixed(3)
 const number=x=>x.toLocaleString('vi-VN')
 const pcm=new Int16Array(Uint8Array.from(atob(t.wav),x=>x.charCodeAt(0)).buffer,44)
 const spectrum=new Int8Array(Uint8Array.from(atob(a.spectrum),x=>x.charCodeAt(0)).buffer)
 const bins=a.fft/2+1
 const stages=['Chuẩn hóa','Chia khung','FFT','Mel','MFCC']
 const count=a.mfcc.length
 const lime='#c5fa38',blue='#83c9f7'
 const axisTime=x=>+(x*t.n/a.rate).toFixed(3)+' s'
 const freq=x=>number(x*a.rate/2)+' Hz'
 const titles=['Dạng sóng theo thời gian','Cửa sổ Hamming','Phổ công suất theo thời gian','Phổ Mel theo thời gian','Hệ số MFCC theo thời gian']
 const explanations=[
  'Trục ngang là thời gian, trục dọc là biên độ theo thang từ −1 đến 1. Mỗi vạch giữ giá trị nhỏ nhất và lớn nhất của một nhóm mẫu.',
  'Mỗi khung gồm 400 mẫu (25 ms), bắt đầu cách nhau 320 mẫu (20 ms). Cửa sổ Hamming giảm biên độ ở hai đầu khung để hạn chế rò rỉ phổ.',
  'FFT 512 điểm chia tín hiệu trong mỗi khung thành 257 mức tần số, cách nhau 31,25 Hz. Màu sáng cho biết công suất mạnh hơn.',
  '26 bộ lọc tam giác gộp năng lượng của phổ FFT theo thang Mel. Các dải thấp hẹp hơn, giúp phân biệt chi tiết hơn ở tần số thấp.',
  'DCT biến đổi log năng lượng của 26 dải Mel. Sau khi bỏ C0, 13 hệ số còn lại mô tả hình dạng phổ của mỗi khung để so sánh bằng DTW.'
 ]
 const fromAudio=()=>Math.min(count-1,Math.floor(audio.currentTime*a.rate/a.step+1e-6))
 let frame=fromAudio()
 const graph=(id,title,legend='',seek=false)=>`<figure><figcaption><b>${title}</b>${legend}</figcaption><canvas id="${id}" aria-label="${title}" role="img" class="${seek?'seek':''}"></canvas></figure>`
 const key=(label,color)=>`<span><i style="background:${color}"></i>${label}</span>`
 const range=()=>`<div class="frame-controls"><b id="frameNo"></b><button aria-label="Khung trước">${ic('left')}</button><input id="frame" aria-label="Chọn khung âm thanh" type="range" min="1" max="${count}"><button aria-label="Khung sau">${ic('right')}</button><output></output></div>`
 function open(stage){
  s.stage=stage
  const menu=stages.map((label,i)=>`<button aria-pressed="${stage===i}"><strong>${i+1}</strong>${label}</button>`).join('')
  let html=`<div class="steps">${menu}</div><h3>${titles[stage]}</h3><p>${explanations[stage]}</p>`
  if(!stage){
   const format=(label,hz,ch,bits,n)=>[label,number(hz)+' Hz',ch===1?'Mono':ch===2?'Stereo':ch+' kênh',bits+' bit',number(n),number(n*ch*bits/8)+' B']
   const info=[format('PCM16 chuẩn',a.rate,1,16,t.n)]
   if(src){
    info.unshift(format('WAV gốc',src.rate,src.channels,src.bits,src.count))
    html+='<div class="wave-pair">'+graph('raw','Trước chuẩn hóa',src.channels>1?key('Kênh 1',blue)+key('Kênh 2','#f5bd74'):key('Mono',blue),true)
   }else html+='<p>Không có thông tin WAV gốc. Biểu đồ dùng PCM16 giải mã từ tệp DPH.</p>'
   html+=graph('normal','Sau chuẩn hóa',key('Mono · 16 kHz',lime),true)
   if(src)html+='</div>'
   html+=table(['Tín hiệu','Tần số lấy mẫu','Kênh','Độ sâu','Mẫu / kênh','Dung lượng PCM'],info)
   html+='<p>Nhấn vào dạng sóng để tua. Dung lượng PCM chưa gồm phần đầu tệp.'+(src?.channels>2?' Chỉ hiển thị hai kênh đầu của WAV.':'')+'</p>'
  }else{
   html+=range()
   if(stage===1)html+=graph('frames','Khung tín hiệu',key('Mẫu gốc',blue)+key('Sau Hamming',lime))+graph('window','Trọng số Hamming')
   else{
    html+=graph('heat',stage===4?'MFCC · '+count+' × 13':stage===3?'Năng lượng từng dải':'Tần số (Hz)','<span id="scale"></span>',true)
    html+=graph('slice',['','','Phổ tần số của khung','Năng lượng 26 dải Mel','13 hệ số của khung'][stage],'<span id="peak"></span>')
    if(stage===4)html+='<div id="coeff"></div>'
    else html+='<p>Đơn vị dB so với công suất lớn nhất trên toàn biểu đồ. Giá trị dưới −80 dB được hiển thị ở mức −80 dB.</p>'
   }
  }
  $('#panel').innerHTML=`<section class="analysis">${html}</section>`
  root.querySelectorAll('.steps button').forEach((b,i)=>b.onclick=()=>open(i))
  if(stage){
   $('#frame').oninput=e=>seek(Number(e.target.value)-1)
   root.querySelectorAll('.frame-controls button').forEach((b,i)=>b.onclick=()=>seek(frame+(i?1:-1)))
  }
  root.plots?.disconnect()
  root.plots=new ResizeObserver(()=>render())
  root.plots.observe($('.analysis'))
  render()
 }
 function seek(i){
  frame=Math.max(0,Math.min(count-1,i))
  audio.pause()
  audio.currentTime=frame*a.step/a.rate
  render()
 }
 function chart(id,lo,hi,xlabel,ylabel=v=>String(+v.toFixed(2)),rows=0,cols=0){
  const canvas=$('#'+id)
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1
  const ctx=canvas.getContext('2d')
  canvas.width=w*dpr;canvas.height=h*dpr
  ctx.scale(dpr,dpr)
  const l=46,top=10,width=w-l-28,height=h-top-28
  const x=v=>l+width*v,y=v=>top+(hi-v)*height/(hi-lo)
  ctx.font='12px "Segoe UI",sans-serif'
  ctx.fillStyle='#bcc4d0'
  ctx.strokeStyle='#353e4c'
  ctx.textAlign='right'
  const ticks=rows===13?6:4
  for(let k=0;k<=ticks;k++){
    const j=rows?Math.round(k*(rows-1)/ticks):k
    const v=lo+j*(hi-lo)/(rows?rows-1:ticks)
    const py=rows?top+height*(1-(j+.5)/rows):y(v)
    ctx.fillText(ylabel(v),l-8,py+4)
    ctx.beginPath();ctx.moveTo(l,py);ctx.lineTo(x(1),py);ctx.stroke()
  }
  ctx.textAlign='center'
  const n=w<430?2:4
  for(let k=0;k<=n;k++){
    const j=Math.round(k*(cols-1)/n)
    ctx.fillText(xlabel(cols?j/(cols-1):k/n),x(cols?(j+.5)/cols:k/n),h-5)
  }
  if(canvas.classList.contains('seek')){
    canvas.onclick=e=>{
     const p=Math.max(0,Math.min(1,(e.offsetX-l)/width))
     if(rows)seek(Math.floor(p*count))
     else audio.currentTime=p*t.n/a.rate
    }
  }
  function line(data,color){
    ctx.beginPath()
    data.forEach((v,i)=>ctx.lineTo(x(i/(data.length-1)),y(v)))
    ctx.strokeStyle=color;ctx.lineWidth=1.6;ctx.stroke()
  }
  function cursor(p){
   ctx.fillStyle='#fff';ctx.fillRect(x(p)-1,top,2,height)
  }
  return {ctx,x,y,width,height,l,top,line,cursor}
 }
 function wave(id,waves,colors){
  const {ctx,x,y,cursor}=chart(id,-1,1,axisTime)
  waves.forEach((values,j)=>{
   ctx.fillStyle=colors[j];ctx.globalAlpha=waves.length>1?.72:1
   values.forEach(([min,max],i)=>ctx.fillRect(x(i/values.length),y(max),Math.max(1,(x(1)-x(0))/values.length),Math.max(1,y(min)-y(max))))
  })
  ctx.globalAlpha=1
  cursor(audio.currentTime*a.rate/t.n)
 }
 let heatmap,limit
 function paintHeat(){
  const stage=s.stage
  const mf=stage===4
  const m=mf?13:stage===3?26:bins
  const lo=stage===2?0:1,hi=stage===2?a.rate/2:m
  const g=chart('heat',lo,hi,x=>+(x*count*a.step/a.rate).toFixed(3)+' s',v=>(mf?'C':'')+Math.round(v),m)
  if(!heatmap||heatmap.height!==m){
    heatmap=document.createElement('canvas')
    heatmap.width=count;heatmap.height=m
    const ctx=heatmap.getContext('2d')
    limit=mf?Math.max(0.000001,...a.mfcc.flat().map(Math.abs)):80
    const palette=mf?[[87,177,255],[25,31,44],[197,250,56]]:[[16,21,34],[33,59,87],[31,124,123],[111,185,86],[205,252,67]]
    for(let i=0;i<count;i++)for(let j=0;j<m;j++){
      const v=mf?a.mfcc[i][j]:stage===3?a.mel[i][j]:spectrum[i*m+j]
      const f=(mf?.5+.5*v/limit:1+v/80)*(palette.length-1)
      const start=Math.min(Math.floor(f),palette.length-2)
      const rgb=palette[start].map((c,k)=>Math.round(c+(palette[start+1][k]-c)*(f-start)))
      ctx.fillStyle='rgb('+rgb.join(',')+')'
      ctx.fillRect(i,m-1-j,1,1)
    }
  }
  $('#scale').innerHTML=mf?`−${limit.toFixed(2)} <i class="scale signed"></i> +${limit.toFixed(2)}`:'−80 <i class="scale"></i> 0 dB'
  g.ctx.imageSmoothingEnabled=false
  g.ctx.drawImage(heatmap,g.l,g.top,g.width,g.height)
  g.cursor((frame+.5)/count)
 }
 function render(){
  if(!$('.analysis'))return
  const stage=s.stage
  if(!stage){
    if(src)wave('raw',src.waves,[blue,'#f5bd74'])
    wave('normal',[a.wave],[lime])
    return
  }
  const start=frame*a.step,pad=Math.max(0,start+a.length-t.n)
  $('#frameNo').textContent=`Khung ${frame+1} / ${count}`
  $('#frame').value=frame+1
  $('#frame').style.setProperty('--v',frame/Math.max(1,count-1)*100+'%')
  $('.frame-controls output').textContent=`${ms(start)} – ${ms(start+a.length)} ms`+(pad?' · Đệm '+pad+' mẫu 0':'')
  const buttons=root.querySelectorAll('.frame-controls button')
  buttons[0].disabled=!frame;buttons[1].disabled=frame===count-1
  if(stage===1){
    const raw=a.window.map((w,i)=>(pcm[start+i]||0)/32768)
    const max=Math.max(0.01,...raw.map(Math.abs))
    const time=x=>ms(x*a.length)+' ms'
    const g=chart('frames',-max,max,time,v=>String(+v.toFixed(4)))
    g.line(raw,blue)
    g.line(raw.map((v,i)=>v*a.window[i]),lime)
    chart('window',0,1,time).line(a.window,lime)
    return
  }
  paintHeat()
  if(stage===2){
    const power=spectrum.slice(frame*bins,(frame+1)*bins)
    chart('slice',-80,0,freq).line(power,lime)
    const max=Math.max(...power)
    $('#peak').textContent=max===-80?'≤ −80 dB':`Đỉnh · ${number(power.indexOf(max)*a.rate/a.fft)} Hz · ${max} dB`
  }else{
    const mf=stage===4
    const values=mf?a.mfcc[frame]:a.mel[frame]
    const n=values.length
    const g=chart('slice',-limit,mf?limit:0,v=>(mf?'C':'Dải ')+Math.round(1+v*(n-1)),undefined,0,n)
    values.forEach((v,i)=>{
      g.ctx.fillStyle=mf&&v<0?blue:lime
      g.ctx.fillRect(g.x((i+.1)/n),g.y(mf?0:-80),g.width*.8/n,g.y(v)-g.y(mf?0:-80))
    })
    if(mf)$('#coeff').innerHTML=table(values.map((_,i)=>'C'+(i+1)),[values.map(v=>v.toFixed(3))])
    else $('#peak').textContent='Đơn vị dB'
  }
 }
 root.syncFrame=()=>{
  const i=fromAudio()
  if(!s.stage||frame!==i){frame=i;render()}
 }
 open(s.stage||0)
}
