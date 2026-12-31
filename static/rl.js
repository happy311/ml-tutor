// Tabular Q-learning and SARSA on a grid. Cells are numbered row by row.
const MOVES=[[-1,0,"↑"],[1,0,"↓"],[0,-1,"←"],[0,1,"→"]];
function makeEnv(w){const items=w.mode=="taxi"?[w.pick]:w.cookies;
 return {states:w.rows*w.cols*2**items.length,items,start:w.start,
 step(pos,mask,a){let r=Math.floor(pos/w.cols)+MOVES[a][0],c=pos%w.cols+MOVES[a][1],next=r*w.cols+c,reward=-1,done=false;
  if(r<0||c<0||r>=w.rows||c>=w.cols||w.blocked.includes(next)){next=pos;reward=-3}
  const i=items.indexOf(next);if(i>=0&&!(mask&1<<i)){mask|=1<<i;reward=10}
  const all=mask==2**items.length-1;
  if(all&&(w.mode!="taxi"||next==w.drop)){done=true;reward=30}
  return {pos:next,mask,reward,done}}}}
function reachable(w){const seen=new Set([w.start]),q=[w.start];while(q.length){const p=q.shift();MOVES.forEach(([dr,dc])=>{const r=Math.floor(p/w.cols)+dr,c=p%w.cols+dc,n=r*w.cols+c;if(r>=0&&c>=0&&r<w.rows&&c<w.cols&&!w.blocked.includes(n)&&!seen.has(n)){seen.add(n);q.push(n)}})}
 return (w.mode=="taxi"?[w.pick,w.drop]:w.cookies).every(x=>seen.has(x))}
function net(ni,nh,no){const rnd=()=>(Math.random()-.5)*.5,W=[...Array(nh)].map(()=>[...Array(ni)].map(rnd)),b=Array(nh).fill(0),V=[...Array(no)].map(()=>Array(nh).fill(0)),c=Array(no).fill(0);
 // inputs are a list of the positions that are 1
 const run=x=>{const h=W.map((r,j)=>Math.tanh(x.reduce((s,i)=>s+r[i],b[j])));return {h,y:V.map((r,k)=>r.reduce((s,v,j)=>s+v*h[j],c[k]))}};
 const train=(x,g,lr)=>{const {h}=run(x),dh=h.map((v,j)=>g.reduce((s,gk,k)=>s+gk*V[k][j],0)*(1-v*v));g.forEach((gk,k)=>{h.forEach((v,j)=>V[k][j]-=lr*gk*v);c[k]-=lr*gk});dh.forEach((d,j)=>{x.forEach(i=>W[j][i]-=lr*d);b[j]-=lr*d})};
 return {run,train,copy:()=>{const n=net(ni,nh,no),r=run;n.run=(()=>{const W2=W.map(a=>[...a]),b2=[...b],V2=V.map(a=>[...a]),c2=[...c];return x=>{const h=W2.map((q,j)=>Math.tanh(x.reduce((s,i)=>s+q[i],b2[j])));return {h,y:V2.map((q,k)=>q.reduce((s,v,j)=>s+v*h[j],c2[k]))}}})();return n}}}
function deepLearn(w,algo,episodes,gamma){const env=makeEnv(w),cells=w.rows*w.cols,n=env.items.length,limit=4*cells*(n+1),rewards=[],x=(p,m)=>[p+cells*(m%(2**n))];
 const size=cells*2**n,soft=y=>{const top=Math.max(...y),e=y.map(v=>Math.exp(v-top)),s=e.reduce((a,b)=>a+b);return e.map(v=>v/s)},pick=p=>{let r=Math.random(),i=0;while(i<3&&(r-=p[i])>0)i++;return i},arg=y=>y.indexOf(Math.max(...y));
 const main=net(size,32,4),critic=net(size,32,1),memory=[];let target=main.copy(),steps=0,batch=[];
 for(let ep=0;ep<episodes;ep++){let pos=env.start,mask=0,total=0;const eps=Math.max(.05,1-ep/(episodes*.6)),trace=[];
  for(let t=0;t<limit;t++){const s=x(pos,mask),probs=algo=="ppo"?soft(main.run(s).y):null,a=probs?pick(probs):Math.random()<eps?Math.floor(Math.random()*4):arg(main.run(s).y),o=env.step(pos,mask,a);
   const tr={s,a,r:o.reward/10,s2:x(o.pos,o.mask),done:o.done,old:probs&&probs[a]};trace.push(tr);total+=o.reward;pos=o.pos;mask=o.mask;
   if(algo=="dqn"){if(memory.length<5000)memory.push(tr);else memory[steps%5000]=tr;if(++steps%200==0)target=main.copy();
    for(let k=0;k<8;k++){const m=memory[Math.floor(Math.random()*memory.length)],y=main.run(m.s).y,goal=m.r+(m.done?0:gamma*Math.max(...target.run(m.s2).y));main.train(m.s,y.map((v,i)=>i==m.a?Math.max(-1,Math.min(1,v-goal)):0),.05)}}
   if(o.done)break}
  rewards.push(total);
  if(algo=="ppo"){const last=trace[trace.length-1];let ret=last.done?0:critic.run(last.s2).y[0];for(let i=trace.length-1;i>=0;i--){ret=trace[i].r+gamma*ret;trace[i].ret=ret}batch.push(...trace);
   if(batch.length>=256){batch.forEach(m=>m.adv=m.ret-critic.run(m.s).y[0]);const mu=batch.reduce((q,m)=>q+m.adv,0)/batch.length,sd=Math.sqrt(batch.reduce((q,m)=>q+(m.adv-mu)**2,0)/batch.length)||1;batch.forEach(m=>m.adv=(m.adv-mu)/sd);for(let e=0;e<4;e++)for(const m of batch){const p=soft(main.run(m.s).y),ratio=p[m.a]/m.old,clipped=(m.adv>0&&ratio>1.2)||(m.adv<0&&ratio<.8);
      main.train(m.s,p.map((v,i)=>(clipped?0:-m.adv*ratio*((i==m.a)-v))+.01*v*(Math.log(v+1e-9)-p.reduce((s,q)=>s+q*Math.log(q+1e-9),0))),.03);critic.train(m.s,[critic.run(m.s).y[0]-m.ret],.03)}batch=[]}}}
 const Q=[...Array(size)].map((_,s)=>main.run([s]).y);let pos=env.start,mask=0,done=false;const path=[{pos,mask}];
 for(let t=0;t<limit&&!done;t++){const o=env.step(pos,mask,arg(Q[x(pos,mask)[0]]));pos=o.pos;mask=o.mask;done=o.done;path.push({pos,mask})}
 return {Q,rewards,path,done,items:env.items}}
function learn(w,{algo="q",episodes=3000,alpha=.2,gamma=.95}={}){
 if(algo=="dqn"||algo=="ppo")return deepLearn(w,algo,episodes,gamma);
 const env=makeEnv(w),cells=w.rows*w.cols,Q=Array.from({length:env.states},()=>[0,0,0,0]),rewards=[],limit=4*cells*(env.items.length+1);
 const best=s=>Q[s].indexOf(Math.max(...Q[s])),choose=(s,e)=>Math.random()<e?Math.floor(Math.random()*4):best(s);
 for(let ep=0;ep<episodes;ep++){const eps=Math.max(.05,1-ep/(episodes*.6));let pos=env.start,mask=0,total=0,a=choose(pos,eps);
  for(let t=0;t<limit;t++){const s=pos+cells*mask,o=env.step(pos,mask,a),s2=o.pos+cells*o.mask,a2=choose(s2,eps);
   const future=o.done?0:algo=="sarsa"?Q[s2][a2]:Math.max(...Q[s2]);
   Q[s][a]+=alpha*(o.reward+gamma*future-Q[s][a]);total+=o.reward;pos=o.pos;mask=o.mask;a=a2;if(o.done)break}
  rewards.push(total)}
 let pos=env.start,mask=0,done=false;const path=[{pos,mask}];
 for(let t=0;t<limit&&!done;t++){const o=env.step(pos,mask,best(pos+cells*mask));pos=o.pos;mask=o.mask;done=o.done;path.push({pos,mask})}
 return {Q,rewards,path,done,items:env.items}}
if(typeof module!="undefined")module.exports={learn,reachable};
