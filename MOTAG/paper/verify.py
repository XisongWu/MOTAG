from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image,ImageChops
import argparse,csv,json,hashlib,sys
here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='Compare all paper outputs to the reference bundle.')
parser.add_argument('output',type=Path,nargs='?')
parser.add_argument('--reference-root',type=Path,default=here.parent/'_local/phase7')
parser.add_argument('--report',type=Path)
args=parser.parse_args()
p=args.reference_root
pub=here if here.name=='paper' else here/'paper'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
 with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.reader(h))
rows=[]
def record(*args):
 print(*args[:3]);rows.append(args)
ref=p/'reference'
draw=args.output or p/'draw'
tables=draw if args.output else p/'tables'
for f in sorted(ref.glob('*.pdf')):
 k=f.stem
 if k=='Fig1':
  record(k,'reference','identical' if sha(f)==sha(draw/f.name) else 'changed','Fig1.pdf',sha(f),sha(draw/f.name));continue
 key=next(a for a,(e,t) in json.loads((pub/'jobs.json').read_text()).items() if k in t)
 with Image.open(f.with_suffix('.png')) as a,Image.open(draw/(k+'.png')) as b:
  status='pixels_equal' if a.size==b.size and all(x==(0,0) for x in ImageChops.difference(a.convert('RGBA'),b.convert('RGBA')).getextrema()) else 'review_%s_%s'%(a.size,b.size)
  if k in ('FigS4','FigS5','FigS6','FigS7') and a.size==b.size and status!='pixels_equal':
   box=ImageChops.difference(a.convert('RGB'),b.convert('RGB')).getbbox()
   def labels(folder):
    return [''.join(e.itertext()) for e in ET.parse(folder/(k+'.svg')).iter('{http://www.w3.org/2000/svg}text')]
   if box and box[0]>=70 and box[1]>=35 and box[2]<=214 and box[3]<=103 and labels(ref)==labels(draw):
    status='number_region_only'
  if k=='Fig2' and status!='pixels_equal' and sha(draw/'Fig2.png')==json.loads((p/'baseline.json').read_text())['Fig2']:
   status='known_layout_difference'
 record(k,'redraw',status,key,sha(f),sha(draw/f.name))
for f in sorted((p/'expected').glob('*.csv')):
 k=f.stem
 a,b=read(f),read(tables/f.name)
 diff=sum(x!=y for x,y in zip(a,b))+abs(len(a)-len(b))
 record(k,'folds' if k=='TableS8' else 'phase6' if k in ['TableS9','TableS10','TableS11'] else 'cells','equal' if not diff else str(diff)+' rows differ',len(a)-1,sha(f),sha(tables/f.name))
with (args.report or p/'verification.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['id','method','comparison','bundle_or_data_rows','reference_pdf_or_csv_sha256','generated_pdf_or_csv_sha256']);w.writerows(rows)
if len(rows)!=32 or any(r[2] not in ('identical','equal','pixels_equal','known_layout_difference','number_region_only') for r in rows):sys.exit(1)


