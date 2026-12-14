import re, random, json

def corpus(R):
    def load(p):return json.loads(p.read_text(encoding='utf8'))
    def save(name,obj):(R/name).write_bytes(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode('utf8'))
    frozen={r['source_id'] for r in load(R/'selection.json')['triviaqa']}
    with (R/'new/test_data/tqa.jsonl').open(encoding='utf8') as fp:t=list(map(json.loads,fp))
    def passages(i):
        return [s.split('\nQuestion:')[0].strip() for s in t[i]['prompt'].split('\nPassage:\n')[1:]]
    def norm(s):return re.sub(r'\W+','',s.casefold())
    def keys(s):return {'title:'+norm(s.splitlines()[0]),'body:'+norm(s.partition('\n')[2])[:300]}
    used=set().union(*(keys(p) for i in frozen for p in passages(i)))
    order=sorted(i for i in range(len(t)) if i not in frozen and '\ufffd' not in t[i]['prompt'])
    random.Random(1891).shuffle(order)
    qa=[]; questions=set()
    for i in order:
        last=t[i]['prompt'].rsplit('\nPassage:\n',1)[-1]
        body,sep,q=last.partition('\nQuestion:\n')
        if not sep or not q.rstrip().endswith('Answer:') or keys(body)&used or norm(q) in questions:continue
        if not 1000<=len(body)<=6200 or not t[i]['answers']:continue
        prompt='Answer the question based on the given passage. Only give me the answer and do not output any other words.\n\nPassage:\n'+last
        qa.append(dict(source_id=i,prompt=prompt,answers=t[i]['answers']))
        used.update(keys(body));questions.add(norm(q))
        if len(qa)==60:break
    docs=[]
    for i in order:
        if i in {x['source_id'] for x in qa}:continue
        kept=[]; pending=set()
        for p in passages(i):
            if len(p)<500 or keys(p)&(used|pending):continue
            kept.append(p); pending.update(keys(p))
        if sum(map(len,kept))<22200:continue
        docs.append(dict(source_id=i,passages=kept))
        used.update(pending)
        if len(docs)==60:break
    print('disjoint docs and QA',len(docs),len(qa))
    assert len(qa)==len(docs)==60
    save('extra.json',dict(docs=docs,qa=qa))
