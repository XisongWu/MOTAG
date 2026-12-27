"""Rebuild manuscript exhibits from locked intermediate data."""
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--inputs',type=Path,default=here.parent/'_local/phase7/inputs')
p.add_argument('--out',type=Path,required=True)
p.add_argument('--only',nargs='+')
args=p.parse_args()
src=args.inputs.resolve()
out=args.out.resolve()
jobs=json.loads((here/'jobs.json').read_text())
ids=['Fig1']+[k for entry,targets in jobs.values() for k in targets]+['Table'+str(i) for i in range(1,5)]+['TableS'+str(i) for i in range(1,12)]
want=set(args.only or ids)
if want-set(ids):p.error(str(want-set(ids)))
if not (here/'lock.json').is_file():sys.exit('Missing lock.json')
if (here/'lock.json').exists():
 for name,h in json.loads((here/'lock.json').read_text()).items():
  f=(src/name[7:] if name.startswith('inputs/') else here/name)
  if hashlib.sha256(f.read_bytes()).hexdigest()!=h:sys.exit('Changed file '+name)
out.mkdir(parents=True,exist_ok=False)
if 'Fig1' in want:shutil.copyfile(src/'Fig1.pdf',out/'Fig1.pdf')
for k in sorted(want):
 if k.startswith('Table'):
  def load(name):
   with (src/'tables'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
    return list(csv.reader(f))
  if k=='TableS8':
   rows=[['seed','fold','concat','MOTAG','delta_pp']]
   for s,f,x,y in load('pairs')[1:]:
    rows.append([s,f,x,y,str(100*(float(y)-float(x)))])
  elif k in ('TableS9','TableS10','TableS11'):
   rows=load(k)
  else:
   rows=[]
   for name,i,j,value,origin in load('cells')[1:]:
    if name!=k:continue
    if int(i)==len(rows):rows.append([])
    if int(j)!=len(rows[int(i)]):raise ValueError(name)
    rows[int(i)].append(value)
  with (out/(k+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
  import html
  with (out/(k+'.html')).open('w',encoding='utf8') as f:
   f.write('<meta charset=utf-8><style>body{font:14px Arial}table{border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid #ccc}th{background:#24445a;color:white}</style><table><caption>'+k+'</caption>')
   for i,row in enumerate(rows):
    tag='td' if i else 'th'
    f.write('<tr>'+''.join('<%s>%s</%s>'%(tag,html.escape(v),tag) for v in row)+'</tr>')
   f.write('</table>')
failed=[]
for key,(entry,targets) in jobs.items():
 if not want.intersection(targets):continue
 print(key,flush=True)
 with tempfile.TemporaryDirectory(dir=out) as tmp:
  root=Path(tmp)
  shutil.copytree(src/key,root,dirs_exist_ok=True)
  shutil.copytree(here/'plots'/key,root,dirs_exist_ok=True)
  for folder in ['figures','results','checks','docs','reports']:(root/folder).mkdir(exist_ok=True)
  cmd=[sys.executable,'-B',str(root/entry)]
  if key=='S3':cmd+=['--root',str(root),'--output',str(root/'report')]
  with (out/(key+'.log')).open('wb') as log:
   result=subprocess.run(cmd,cwd=tmp,env=dict(os.environ,MPLBACKEND='Agg',PYTHONIOENCODING='utf-8'),stdout=log,stderr=subprocess.STDOUT)
  for k,stem in targets.items():
   if k not in want:continue
   if result.returncode or not all((root/(stem+ext)).is_file() for ext in ['.pdf','.png']):
    failed.append(k);continue
   for ext in ['.pdf','.svg','.png']:
    file=root/(stem+ext)
    if file.exists():shutil.copyfile(file,out/(k+ext))
if failed:sys.exit('Failed: '+str(failed))

