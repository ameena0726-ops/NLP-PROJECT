import json, math, csv, time, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nb
P=Path(__file__).resolve().parent.parent; D=P/'dataset/processed'; R=P/'results/part2'; R.mkdir(exist_ok=True); G=P/'plots/part2'; G.mkdir(exist_ok=True)
data=json.load(open(D/'tokenized_data.json')); vocab=json.load(open(D/'vocabulary.json')); V=len(vocab); bos=vocab['<s>']; eos=vocab['</s>']; inv={v:k for k,v in vocab.items()}; subsets=json.load(open(P/'results/part4/training_subset_indices.json'))
# exploration of preserved corpus, not raw source
stats=[]; counts=Counter()
for k,ss in data.items():
 c=Counter(w for sent in ss for w in sent[1:-1]); stats.append(dict(split=k,sentences=len(ss),lexical_tokens=sum(c.values()),mean_length=sum(c.values())/len(ss),encoded_types=len(c),unique_sentences=len(set(map(tuple,ss))))); counts.update(c if k=='train' else {})
pd.DataFrame(stats).to_csv(R/'dataset_statistics.csv',index=False)
pd.DataFrame([(inv[w],n) for w,n in counts.most_common(20)],columns=['word','count']).to_csv(R/'top20_encoded_train.csv',index=False)
plt.figure(figsize=(7,4)); plt.loglog(range(1,len(counts)+1),sorted(counts.values(),reverse=True)); plt.xlabel('Rank'); plt.ylabel('Frequency'); plt.title('Encoded training vocabulary frequency'); plt.tight_layout(); plt.savefig(G/'word_frequency.png'); plt.close()
# exact raw-token statistics from saved ablation flat train
ab=json.load(open(D/'ablation_data.json')); print('ablation keys',ab.keys(),flush=True)
raw=Counter(ab['original']); pd.DataFrame(raw.most_common(20),columns=['word','count']).to_csv(R/'top20_original_train.csv',index=False)
json.dump({'original_training_tokens':sum(raw.values()),'original_training_types':len(raw),'hapax':sum(n==1 for n in raw.values()),'encoded_vocabulary':V},open(R/'exploration_summary.json','w'),indent=2)
# E4 efficient single pass counts per subset and order; chain uses tuple prefix counts only on test traversal via trie
import sys; sys.path.insert(0,str(P)); from src.statistical_lm import NGramLM,ChainRuleLM,two_step_forecast
rows=pd.read_csv(R/'statistical_size_experiments.csv').to_dict('records') if (R/'statistical_size_experiments.csv').exists() else []; acc=[]; examples=[]
for pct in [10,25,50,100]:
 train=[data['train'][i] for i in subsets[str(pct)]]
 for order in [2,3,4,0]:
  name={0:'Chain Rule',2:'Bigram',3:'Trigram',4:'4-gram'}[order]
  if any(r['training_percentage']==pct and r['model']==name for r in rows): continue
  t=time.time(); model=NGramLM(train,V,order=order,smoothing_k=0) if order else ChainRuleLM(train,V)
  name={0:'Chain Rule',2:'Bigram',3:'Trigram',4:'4-gram'}[order]
  if order: contexts=len(model.context_counts[order]); table=model.ngram_counts[order]; ct=model.context_counts[order]
  else:
   stack=[model.root]; contexts=0
   while stack:
    node=stack.pop(); contexts+=bool(node[1]); stack.extend(node[1].values())
  sums=[0.,0.]; zeros=[0,0]; total=0; hits=[0,0]; cache={}
  for sent in data['test']:
   bad=False; node=model.root if not order else None
   for i,w in enumerate(sent[1:],1):
    if order:
     ctx=tuple(([bos]*(order-1)+sent[:i])[-(order-1):]); n=table[ctx+(w,)]; den=ct[ctx]
    else:
     children=node[1] if node else {}; child=children.get(w); n=child[0] if child else 0; den=sum(c[0] for c in children.values()); node=child
    total+=1
    if n: sums[0]+=math.log(n/den)
    else: bad=True
    sums[1]+=math.log((n+1)/(den+V))
   zeros[0]+=bad
  for j,k in enumerate([0,1]): rows.append(dict(training_percentage=pct,model=name,smoothing_k=k,perplexity=math.inf if zeros[j] else math.exp(-sums[j]/total),zero_sentence_pct=100*zeros[j]/len(data['test']),contexts=contexts))
  if pct==100 and order==2:
   forecast=two_step_forecast(model,vocab['the']); pd.DataFrame([(inv[w],p) for w,p in sorted(forecast.items(),key=lambda x:-x[1])],columns=['word','probability']).to_csv(R/'two_step_forecast.csv',index=False)
  del model
  if order: del table,ct
  else: del node,children,child,stack
  import gc; gc.collect()
  print(pct,name,round(time.time()-t,2),flush=True)
  pd.DataFrame(rows).to_csv(R/'statistical_size_experiments.csv',index=False)
for metric in ['perplexity','zero_sentence_pct']:
 plt.figure(figsize=(8,4.5)); df=pd.DataFrame(rows); df=df[df.smoothing_k==(1 if metric=='perplexity' else 0)]
 for name,group in df.groupby('model'): plt.plot(group.training_percentage,group[metric],marker='o',label=name)
 if metric=='perplexity': plt.yscale('log')
 plt.xlabel('Training data (%)'); plt.ylabel(metric.replace('_',' ')); plt.legend(); plt.tight_layout(); plt.savefig(G/(metric+'.png')); plt.close()
