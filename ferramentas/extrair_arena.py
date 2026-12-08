import sqlite3,json,re,sys
db,out=sys.argv[1],sys.argv[2]
c=sqlite3.connect(f'file:{db}?mode=ro&immutable=1',uri=True)
T=lambda t:dict(c.execute(f"select LocId,Loc from Localizations_{t} where Formatted=1"))
en,pt=T('enUS'),T('ptBR')
def cl(s):
  s=(s or '').replace('#NoTranslationNeeded','')
  s=re.sub(r'</?(nobr|indent|i|b)[^>]*>','',s)
  s=re.sub(r'\{((?:o[0-9A-Z/]+)+)\}',lambda m:''.join('{'+x+'}' for x in re.findall(r'o([0-9A-Z]+)',m.group(1))),s)
  return s.replace('‑','-')
tid=dict(c.execute("select Id,TextId from Abilities"))
cols=[r[1] for r in c.execute("pragma table_info(Cards)")]
grp={}
for r in c.execute("select * from Cards"): grp[r[0]]=dict(zip(cols,r))
def face(d):
  ab=[]
  for a in (d['AbilityIds'] or '').split(','):
    if not a: continue
    p=a.split(':'); loc=int(p[1]) if len(p)>1 and p[1] else tid.get(int(p[0]))
    ab.append(cl(pt.get(loc,'')))
  ty=cl(pt.get(d['TypeTextId'],'')+(' — '+pt.get(d['SubtypeTextId'],'') if d['SubtypeTextId'] else ''))
  return [cl(pt.get(d['TitleId'])),ty,'\n'.join(x for x in ab if x)]
res={}
for g,d in sorted(grp.items()):
  if d['IsToken'] or d['IsRebalanced'] or d['IsDigitalOnly'] or not d['IsPrimaryCard']: continue
  if d['LinkedFaceType'] not in (0,None) and d['LinkedFaceType']!=0:
    pass
  n=cl(en.get(d['TitleId']))
  if not n or n in res and False: continue
  r=face(d)
  if d['LinkedFaceGrpIds']:
    b=grp.get(int(d['LinkedFaceGrpIds'].split(',')[0]))
    if b: r+= [cl(en.get(b['TitleId']))]+face(b)
  res[n]=r  # mais recente vence (GrpId crescente)
json.dump(res,open(out,'w'),ensure_ascii=False,separators=(',',':'))
print(len(res))
