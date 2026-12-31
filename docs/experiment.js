// Independent, dependency-free version of one paired transform.
// Each complex array uses interleaved real and imaginary values, u fastest.
globalThis.AlmanDemo = (() => {
  'use strict';
  const zeros = n => new Float64Array(2 * n);
  function roots(m) {
    const w = zeros(m);
    for (let j = 0; j < m; j++) {
      const a = -2 * Math.PI * j / m;
      w[2*j] = Math.cos(a);
      w[2*j+1] = Math.sin(a);
    }
    w[m+1] = 0;
    if (m >= 4) { w[m/2] = 0; w[3*m/2] = 0; }
    return w;
  }
  function input(m, seed) {
    let state = seed;
    const random = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 4294967296;
    };
    const data = zeros(m*m), turn = seed * .631;
    for (let v = 0; v < m; v++) for (let u = 0; u < m; u++) {
      const i = 2 * (u + m*v);
      const x = (u+.5)/m-.5, y = (v+.5)/m-.5;
      const r = Math.hypot(x,y), a = Math.atan2(y,x) + turn;
      const radius = .274 + .062 * Math.cos(5*a) + .034 * Math.sin(3*a);
      const wave = Math.cos(29*x - 23*y + turn);
      const envelope = Math.exp(-1900*(r-radius)**2) + .35 * Math.exp(-54*r*r);
      data[i] = envelope * (.97 + .27 * wave) + .04 * (random()-.5);
      data[i+1] = envelope * Math.sin(4*a) + .04 * (random()-.5);
    }
    return data;
  }
  function chirp(data,m,w,reverse) {
    const out = zeros(m*m);
    for (let v = 0; v < m; v++) for (let u = 0; u < m; u++) {
      const j = 2*(u+m*v), i = reverse ? data.length-j-2 : j;
      const k = 2*(u*v%m);
      out[j] = data[i]*w[k] - data[i+1]*w[k+1];
      out[j+1] = data[i]*w[k+1] + data[i+1]*w[k];
    }
    return out;
  }
  // Straight matrix-vector products along one axis. Kept independent
  // of both the native implementation and the phase identity.
  function axis(data,m,w,pitch,inverse=false) {
    const out = zeros(m*m);
    const scale = inverse ? 1/m : 1;
    for (let i=0;i<m;i++) {
      const start = pitch===m ? i : i*m;
      for (let a=0;a<m;a++) {
        let re=0, im=0;
        for (let b=0;b<m;b++) {
          const j = 2*(start + pitch*b), k = 2*((a*b)&(m-1));
          const x = data[j], y=data[j+1], c=w[k], s=inverse?-w[k+1]:w[k+1];
          re += c*x-s*y; im += s*x+c*y;
        }
        const k=2*(start+pitch*a);
        out[k]=re*scale;out[k+1]=im*scale;
      }
    }
    return out;
  }
  function shift(data,m) {
    const out=zeros(m*m);
    for (let e=0;e<m;e++) for (let u=0;u<m;u++) {
      const i=2*(u+m*e), j=2*((u+e)%m+m*e);
      out[j]=data[i];out[j+1]=data[i+1];
    }
    return out;
  }
  const plus=(a,b)=>[a[0]+b[0],a[1]+b[1]];
  const minus=(a,b)=>[a[0]-b[0],a[1]-b[1]];
  const mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]];
  const scale=(a,q)=>[q*a[0],q*a[1]];
  const one=[1,0], zero=[0,0];

  // Appendix G, one live column. Evaluate the lower coefficient of the
  // two-copy action at a fixed data frequency. The browser uses characters
  // here. The C++ folded path evaluates these projections by residue sums.
  function leakage(m, w, xi, eta) {
    const root=j=>{const k=2*(j&(m-1));return [w[k],w[k+1]];};
    const v=root(eta), z=root(eta*eta);
    const spike=eta===m-1?scale(z,m):zero;
    const dc=mul(v,minus(spike,[2,0]));
    const c3=mul(mul(v,v),v);
    const dc3=scale(mul(mul(v,v),dc),3);
    const factors=[];
    for(let p=-1;p%m;p*=-2)factors.push(p);
    let dl=zero;
    for(let h=factors.length-1;h>=0;h--) {
      const f=(factors[h]*xi)&(m-1);
      const k=root(f*eta), l=root(-2*f*eta);
      const dk=scale(mul(k,minus(z,one)),3);
      const jump=mul(v,root(-f*eta)), e=minus(one,jump);
      const a=plus(spike,plus([f===0?m-4:-4,0],f===eta?scale(z,m):zero));
      const de=scale(mul(jump,a),-1);
      const e2=mul(e,e);
      const err=mul(e2,minus(e,[3,0]));
      const derr=scale(mul(de,minus(e2,scale(e,2))),3);
      const left=minus(scale(dc,3),plus(mul(dc3,l),mul(c3,dl)));
      dl=scale(minus(left,plus(mul(dk,err),mul(k,derr))),.5);
    }
    // Reading sign zero after the three Whitehead passes and X selects
    // 2W-W^3. Its lower coefficient at this boundary is -K^2 d(W_-).
    return scale(mul(root(2*xi*eta),dl),-1);
  }
  function output(plane,m,w) {
    const data=chirp(plane,m,w,false), out=zeros(m*m);
    for(let v=0;v<m;v++)for(let u=0;u<m;u++){
      // Undo the exchange of coordinates and the reversed second input.
      const j=2*((m-v)%m+m*((m-u)%m)), i=2*(u+m*v);
      const k=2*((-u-v)&(m-1));
      out[i]=m*(w[k]*data[j]-w[k+1]*data[j+1]);
      out[i+1]=m*(w[k]*data[j+1]+w[k+1]*data[j]);
    }
    return out;
  }
  function relative(x,y) {
    let err=0,n=0;
    for(let i=0;i<x.length;i++){err+=(x[i]-y[i])**2;n+=y[i]**2;}
    return Math.sqrt(err/n);
  }

  function run(m,seed=17){
    if(!Number.isInteger(m)||m<2||m>256||(m&(m-1)))throw Error('Use a power of two from 2 through 256');
    const w=roots(m), x=input(m,seed);
    const reference=axis(axis(x,m,w,1),m,w,m);
    const initial=chirp(x,m,w,true);
    const partial=axis(initial,m,w,m);
    // Skipping the translation makes the two axis transforms cancel.
    const unshifted=output(initial,m,w);
    const moved=shift(partial,m);
    const exact=axis(moved,m,w,m,true);
    const corrected=output(exact,m,w);
    const source=axis(axis(chirp(x,m,w,false),m,w,m),m,w,1);
    for(let e=0;e<m;e++)for(let f=0;f<m;f++){
      const j=2*(e*m+f);
      const a=leakage(m,w,f,e);
      const z=mul(a,[source[j],source[j+1]]);
      source[j]=z[0];source[j+1]=z[1];
    }
    const leak=axis(axis(source,m,w,1,true),m,w,m,true);
    for(let j=0;j<leak.length;j++)leak[j]+=exact[j];
    const uncorrected=output(leak,m,w);
    return {m,seed,x,reference,partial,moved,corrected,uncorrected,unshifted,skipped:relative(unshifted,reference),
      on:relative(corrected,reference),off:relative(uncorrected,reference)};
  }
  function samples(signal) {
    const rows = new Array(signal.x.length/2);
    for (let j=0;j<rows.length;j++) rows[j]=signal.x[2*j]+' '+signal.x[2*j+1];
    return rows.join('\n')+'\n';
  }
  // Reconstruct from the actual output with an independent inverse DFT.
  function reconstruct(data,m) {
    const w=roots(m);
    return axis(axis(data,m,w,1,true),m,w,m,true);
  }
  return {run,samples,reconstruct};
})();
