const TYPES={
 supervised:["Supervised learning","Learns from examples where the right answer (the target column) is known, then predicts it for new rows.","Classification and regression"],
 unsupervised:["Unsupervised learning","Finds structure in data with no target: natural groups, compressed signals and unusual rows.","Clustering, dimensionality reduction, anomaly detection"],
 reinforcement:["Reinforcement learning","An agent tries actions, receives rewards and learns a strategy that earns the most over time.","Policy and value learning"],
 deep:["Deep learning","Stacks layers of neurons to learn complex patterns. It can be used within all three types above.","Neural networks"]};
/* id: [type, name, what it is, how it works, use it when, watch out for, can run in workspace] */
const A={
 regression:["supervised","Linear regression","Predicts a number with a weighted sum.","Chooses the weights that minimise squared errors.","the relationship is roughly straight","outliers and curved patterns",1],
 logistic:["supervised","Logistic regression","Predicts class probabilities.","A weighted sum is squashed into a probability.","you need an explainable classifier","curved class boundaries",1],
 svm:["supervised","Support vector machine","Separates classes with the widest margin.","Only the closest points, the support vectors, set the boundary.","the data is small or medium sized","slow on large data, needs scaling",1],
 tree:["supervised","Decision tree","A chain of yes/no questions.","Each split is chosen to make the groups purer.","you want readable rules","overfits when deep",1],
 forest:["supervised","Random forest","Many trees that vote.","Each tree sees a random sample of rows and features.","you want a strong default for tables","harder to explain than one tree",1],
 extra:["supervised","Extra trees","A forest with random split points.","Extra randomness reduces variation between runs.","you want a fast forest","may need more trees",1],
 boost:["supervised","Gradient boosting","Trees built one after another.","Each small tree corrects the errors so far.","accuracy on tables matters","needs tuning, can overfit",1],
 ada:["supervised","AdaBoost","Focuses on hard rows.","Rows predicted wrongly get more weight next round.","simple models need a lift","noisy labels",1],
 knn:["supervised","K nearest neighbours","Predicts from similar rows.","Finds the k closest rows and lets them vote.","the data is small","slow to predict, needs scaling",1],
 bayes:["supervised","Naive Bayes","A probability-based classifier.","Multiplies the evidence from each feature.","you need a quick baseline","features that depend on each other",1],
 neural:["deep","MLP neural network","Layers of connected neurons.","Adam adjusts the weights to reduce the error.","patterns are non-linear","needs more data and scaling",1],
 tabnet:["deep","TabNet","An attention network for tables.","Picks which columns to look at, step by step.","tables are large","heavy to train",1],
 resnet:["deep","Tabular ResNet","A deep network with shortcut links.","Skip connections keep deep layers trainable.","you have many rows","overkill for small data",1],
 cnn:["deep","1D convolutional network","Finds local patterns in sequences.","Small filters slide along ordered values.","columns are a time series","column order must mean something",1],
 kmeans:["unsupervised","K-means clustering","Splits rows into k groups.","Moves k centres until the groups settle.","groups are roughly round","you must choose k",1],
 pca:["unsupervised","PCA","Compresses many columns into a few.","Finds the directions with the most spread.","columns are correlated","only captures straight-line structure",1],
 dbscan:["unsupervised","DBSCAN","Density-based clustering.","Joins crowded points and marks lonely ones as outliers.","clusters have odd shapes","sensitive to the distance setting",1],
 autoencoder:["deep","Autoencoder","A network that rebuilds its input.","Squeezes data through a narrow layer; badly rebuilt rows are unusual.","anomalies are subtle","needs plenty of data",1],
 qlearning:["reinforcement","Q-learning","Learns a table of action values.","After each reward, nudges the value of that state and action.","states and actions are few","the table grows quickly",1],
 bandit:["reinforcement","Multi-armed bandit","One-step choices with rewards.","Balances trying new options with using the best one.","choosing between ads or prices","ignores long-term effects",1],
 dqn:["reinforcement","Deep Q-network","Q-learning with a neural network.","The network estimates action values for large state spaces.","states are images or many numbers","can be unstable",1],
 ppo:["reinforcement","PPO","Improves a policy directly.","Takes limited-size update steps so learning stays stable.","actions are continuous","needs many interactions",1]};
const TASKS=[["Classification","Assigns each row to a category, such as churn yes or no."],["Regression","Predicts a number, such as a house price."],["Clustering","Groups similar rows without labels."],["Dimensionality reduction","Compresses many columns into a few."],["Anomaly detection","Flags rows that differ sharply from normal."],["Policy and value learning","Learns which action earns the most reward over time."]];
const h=(t,a,...k)=>{const e=Object.assign(document.createElement(t),a);e.append(...k);return e};
const link=(href,text,cls="btn")=>h("a",{href,className:cls},text);
const card=(tag,title,text,a)=>h("article",{className:"card"},h("span",{className:"tag"},tag),h("h3",{},title),h("p",{},text),a);
const grid=items=>h("div",{className:"grid"},...items);
const algoCards=t=>grid(Object.entries(A).filter(([,v])=>v[0]==t).map(([id,v])=>card(t=="reinforcement"?"Play it":v[6]?"Run on your CSV":"Learn only",v[1],v[2],link("/algo.html?id="+id,"Open "+v[1]))));
function render(page){
 const q=new URLSearchParams(location.search),m=document.getElementById("main");
 document.getElementById("out").onclick=async()=>{await fetch("/api/logout",{method:"POST"});location="/login.html"};
 if(page=="tasks"){m.append(h("h1",{},"Your tasks"));const box=h("div",{className:"grid"});m.append(box);
  fetch("/api/tasks").then(r=>r.json()).then(list=>{if(!list.length)box.append(h("p",{},"No tasks yet. Train a model in the CSV workspace."));
   list.forEach(t=>{const del=h("button",{},"Delete"),c=card(t.created+" UTC",t.title,t.summary,h("p",{},link("/workspace.html?task="+t.id+"#pdf","Download PDF")," ",link("/workspace.html?task="+t.id,"View","")," ",del));
    del.onclick=async()=>{if(del.textContent=="Delete"){del.textContent="Confirm delete";return}await fetch("/api/tasks/"+t.id,{method:"DELETE"});c.remove()};box.append(c)})})}
 if(page=="home")m.append(h("h1",{},"How do machines learn from data?"),h("p",{},"Choose a learning type, read how it works, then apply it."),
  grid(["supervised","unsupervised","reinforcement"].map(t=>card("Learning type",TYPES[t][0],TYPES[t][1],link("/type.html?id="+t,"Apply "+TYPES[t][0].split(" ")[0])))),
  h("h2",{},"ML tasks and summaries"),grid(TASKS.map(([n,s])=>h("article",{className:"card"},h("h3",{},n),h("p",{},s)))));
 if(page=="hub")for(const [t,v] of Object.entries(TYPES))m.append(h("h2",{},v[0]),h("p",{},v[1]),algoCards(t),h("p",{},link("/type.html?id="+t,"Open the "+v[0].toLowerCase()+" page","")));
 if(page=="type"&&q.get("id")=="reinforcement")m.append(h("p",{},link("/rl.html","Open the grid playground")));
 if(page=="type"){const t=TYPES[q.get("id")]?q.get("id"):"supervised";m.append(link("/hub.html","← Algorithms hub",""),h("h1",{},TYPES[t][0]),h("p",{},TYPES[t][1]),algoCards(t))}
 if(page=="algo"){const id=A[q.get("id")]?q.get("id"):"regression",[t,name,what,how,when,watch,run]=A[id];
  m.append(link("/type.html?id="+t,"← "+TYPES[t][0],""),h("h1",{},name),h("p",{},what),grid([["How it works",how],["Use it when",when],["Watch out for",watch]].map(([a,b])=>h("article",{className:"card"},h("h3",{},a),h("p",{},b)))),
  h("p",{},t=="reinforcement"?link(id=="bandit"?"/bandit.html":"/rl.html","Open the playground"):run?link("/workspace.html?algo="+id,"Apply to my CSV"):"This one is explained here but cannot be run in the workspace yet."))}}
