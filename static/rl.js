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
function learn(w,{algo="q",episodes=3000,alpha=.2,gamma=.95}={}){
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
