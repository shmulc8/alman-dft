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
  const rebuilt=new WeakMap();
  function draw(canvas,array,center,logarithmic,scale=array) {
    const ctx=canvas.getContext('2d');
    canvas.width=canvas.height=m;
    const pixels=ctx.createImageData(m,m);
    let max=0;
    for(let i=0;i<scale.length;i+=2)max=Math.max(max,Math.hypot(scale[i],scale[i+1]));
    for(let i=0;i<m*m;i++) {
      let j=i;
      if(center)j=((i%m+m/2)%m)+m*((Math.floor(i/m)+m/2)%m);
      const s=Math.min(1,Math.hypot(array[2*j],array[2*j+1])/(max||1));
      const t=(logarithmic?Math.log1p(75*s)/Math.log(76):Math.sqrt(s))*(palette.length-1);
      const k=Math.min(palette.length-2,Math.floor(t));
      for(let c=0;c<3;c++)pixels.data[4*i+c]=palette[k][c]+(palette[k+1][c]-palette[k][c])*(t-k);
      pixels.data[4*i+3]=255;
    }
    ctx.putImageData(pixels,0,0);
  }
  function display(){
    byId('shift').textContent=!shifted?'Restore the row shift':!enabled?'Restore correction':'Skip the row shift';
    byId('toggle').disabled=!shifted||!result;
    byId('toggle').setAttribute('aria-checked',String(shifted&&enabled));
    byId('togname').textContent=shifted?(enabled?'on':'off'):'unavailable';
    byId('middle-label').textContent=shifted?'Shifted rows':'Unshifted rows';
    byId('shear').setAttribute('aria-label',shifted?'Shifted frequency rows':'Unshifted frequency rows');
    if(!result)return;
    const error=!shifted?result.skipped:enabled?result.on:result.off;
    const output=!shifted?result.unshifted:enabled?result.corrected:result.uncorrected;
    if(!rebuilt.has(output))rebuilt.set(output,AlmanDemo.reconstruct(output,m));
    const match=error<1e-9;
    stage.classList.toggle('off',!match);
    byId('inside').classList.toggle('off',!match);
    byId('err').textContent=error.toExponential(3).replace('e-','e−');
    byId('state').textContent=match?'Images match':'Mismatch';
    byId('explain').textContent=!shifted?
      'Without the shift, the two column transforms undo each other. The waves no longer describe the original image.':
      !enabled?'Without correction, part of a second image leaks into the result. Restore correction to remove it.':
      match?'The row shift mixes information from different columns. The waves contain enough information to rebuild the original.':
      'The computed waves differ from the direct Fourier transform.';
    byId('meaning').textContent=match?
      'Only a tiny rounding error separates the two Fourier results. We check every frequency, including its phase.':
      'The computed frequencies disagree with the direct calculation. The error measures the difference across all frequencies.';
    draw(byId('rebuilt'),rebuilt.get(output),false,false,result.x);
    draw(byId('shear'),shifted?result.moved:result.partial,false,true);
    draw(byId('answer'),output,true,true,result.reference);
    draw(byId('expected'),result.reference,true,true);
    byId('shift').disabled=false;
  }
  function compute(){
    const current=++job;
    result=null;
    byId('download').disabled=true;
    byId('shift').disabled=true;
    byId('toggle').disabled=true;
    byId('replay').textContent='./build/alman ablate '+m+' --input '+fileName();
    for(const b of buttons.children)b.setAttribute('aria-pressed',String(Number(b.textContent)===m));
    byId('explicit').textContent=format(16*m**5);
    byId('plane').textContent=format(16*m*m);
    const rows=Math.min(m,Math.max(1,Math.floor(1024/m)));
    byId('control').textContent=format(8*16*m*rows);
    byId('rows').textContent=rows+' frequency rows × 8 labels';
    byId('shape').textContent=m+' × '+m+' pixels';
    byId('state').textContent='Computing…';
    byId('explain').textContent='Calculating the waves in your browser…';
    byId('err').textContent='…';
    byId('commands').textContent=[
      'cmake -S . -B build -DCMAKE_BUILD_TYPE=Release',
      'cmake --build build -j',
      './build/alman ablate '+m+' --mode folded',
      './build/alman_controls --pair 256 --patient --quick --plan'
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
    if(!enabled)enabled=true;
    else shifted=!shifted;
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
  // Direct links from the README should also reveal the correction switch.
  function revealDetails(){
    if(location.hash==='#inside')byId('inside').open=true;
  }
  window.addEventListener('hashchange',revealDetails);
  revealDetails();
  compute();
})();
