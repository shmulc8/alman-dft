(() => {
  'use strict';
  const byId=id=>document.getElementById(id);
  const buttons=byId('sizes');
  const stage=document.querySelector('.stage');
  let m=256, seed=17, enabled=true, shifted=true, result=null, job=0;
  const format=bytes=>{
    const i=Math.floor(Math.log2(bytes)/10);
    return (bytes/2**(10*i))+' '+['B','KiB','MiB','GiB','TiB','PiB'][i];
  };
  const palette=[[4,18,24],[5,46,56],[8,101,109],[32,180,158],[158,240,188],[252,255,215]];
  function draw(canvas,array,center,logarithmic) {
    const ctx=canvas.getContext('2d');
    canvas.width=canvas.height=m;
    const pixels=ctx.createImageData(m,m);
    let max=0;
    for(let i=0;i<array.length;i+=2)max=Math.max(max,Math.hypot(array[i],array[i+1]));
    for(let i=0;i<m*m;i++) {
      let j=i;
      if(center)j=((i%m+m/2)%m)+m*((Math.floor(i/m)+m/2)%m);
      const s=Math.hypot(array[2*j],array[2*j+1])/(max||1);
      const t=(logarithmic?Math.log1p(75*s)/Math.log(76):Math.sqrt(s))*(palette.length-1);
      const k=Math.min(palette.length-2,Math.floor(t));
      for(let c=0;c<3;c++)pixels.data[4*i+c]=palette[k][c]+(palette[k+1][c]-palette[k][c])*(t-k);
      pixels.data[4*i+3]=255;
    }
    ctx.putImageData(pixels,0,0);
  }
  function display(){
    byId('shift').setAttribute('aria-checked',String(shifted));
    byId('shiftname').textContent=shifted?'on':'off';
    byId('toggle').disabled=!shifted;
    byId('toggle').setAttribute('aria-checked',String(enabled));
    byId('togname').textContent=shifted?(enabled?'on':'off'):'—';
    byId('middle-label').textContent=shifted?'Shifted rows':'Unshifted rows';
    byId('shear').setAttribute('aria-label',shifted?'Shifted frequency rows':'Unshifted frequency rows');
    stage.classList.toggle('off',!shifted||!enabled);
    if(!result)return;
    const error=!shifted?result.skipped:enabled?result.on:result.off;
    byId('err').textContent=error.toExponential(3).replace('e-','e−');
    byId('state').textContent=error<1e-9?'Matches direct DFT':!shifted?'Shift skipped':!enabled?'Leakage visible':'Mismatch';
    byId('explain').textContent=!shifted?
      'The two transforms along the same axis now cancel. Turn the row shift back on to recover the missing step.':
      enabled?'The separate two-copy circuit needs a correction. Switch it off to see the first copy leak into the second.':
      'Part of the first signal leaked into the second copy. Turn correction back on to recover the transform.';
    draw(byId('shear'),shifted?result.moved:result.partial,false,true);
    draw(byId('answer'),!shifted?result.unshifted:enabled?result.corrected:result.uncorrected,true,true);
  }
  function compute(){
    const current=++job;
    result=null;
    byId('download').disabled=true;
    byId('replay').textContent='./build/alman ablate '+m+' --input '+fileName();
    for(const b of buttons.children)b.setAttribute('aria-pressed',String(Number(b.textContent)===m));
    byId('explicit').textContent=format(16*m**5);
    byId('plane').textContent=format(16*m*m);
    const rows=Math.min(m,Math.max(1,Math.floor(1024/m)));
    byId('control').textContent=format(8*16*m*rows);
    byId('rows').textContent=rows+' frequency rows × 8 labels';
    byId('shape').textContent=m+' × '+m+' complex input';
    byId('state').textContent='Computing…';
    byId('err').textContent='…';
    byId('commands').textContent=[
      'cmake -S . -B build -DCMAKE_BUILD_TYPE=Release',
      'cmake --build build -j',
      './build/alman ablate '+m+' --mode folded',
      './build/alman_bench --pair '+m+' --mode stream --patient --samples 11 --ms 40'
    ].join('\n');
    requestAnimationFrame(()=>setTimeout(()=>{
      if(current!==job)return;
      try{
        result=AlmanDemo.run(m,seed);
        draw(byId('signal'),result.x,false,false);
        display();
        byId('download').disabled=false;
        byId('load-error').hidden=true;
      }catch(error){
        byId('load-error').hidden=false;
        byId('state').textContent='Unable to compute';
        console.error(error);
      }
    },0));
  }
  for(const order of [4,8,16,32,64,128,256]){
    const b=document.createElement('button');
    b.textContent=String(order);
    b.addEventListener('click',()=>{m=order;compute();});
    buttons.appendChild(b);
  }
  byId('shift').addEventListener('click',()=>{
    shifted=!shifted;
    enabled=true;
    display();
  });
  byId('toggle').addEventListener('click',()=>{enabled=!enabled;display();});
  byId('shuffle').addEventListener('click',()=>{seed+=7;compute();});
  const fileName=()=>'signal-'+m+'-'+seed+'.txt';
  byId('download').addEventListener('click',()=>{
    if(!result)return;
    const url=URL.createObjectURL(new Blob([AlmanDemo.samples(result)],{type:'text/plain'}));
    const a=document.createElement('a');
    a.href=url;
    a.download=fileName();
    a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  byId('copy').addEventListener('click',async()=>{
    try{
      await navigator.clipboard.writeText(byId('commands').textContent);
      byId('copy').textContent='Copied';
    }catch{
      const range=document.createRange();
      range.selectNodeContents(byId('commands'));
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      byId('copy').textContent='Selected';
    }
    setTimeout(()=>{byId('copy').textContent='Copy';},1800);
  });
  compute();
})();
