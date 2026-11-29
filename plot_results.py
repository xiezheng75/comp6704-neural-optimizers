"""Draw the report's two vector figures from the saved observations.

From this directory run: python plot_results.py
Dependencies: reportlab, pypdfium2, Pillow (the PDF version is fully vector).
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
import pypdfium2 as pdfium

HERE = Path(__file__).resolve().parent
DATA = HERE / 'reproduced'
OUT = DATA / 'figures'
WIDTH, HEIGHT = 468, 196
METHODS = {
    'SGD': ('#383838', []), 'Momentum': ('#BE4C00', [4, 1.8]),
    'NAG': ('#7B4191', [1.2, 1.6]), 'AdaGrad': ('#0072B2', []),
    'RMSProp': ('#008568', [4.7, 2.1]), 'Adam': ('#A12C64', []),
    'AdamW': ('#875400', [2.6, 1.7]),
}
DARK, GREY = '#202020', '#515151'

def read(name):
    with (DATA / name).open(newline='') as stream:
        return list(csv.DictReader(stream))

def label(cv, x, y, s, size=8, align='left', color=DARK, bold=False):
    cv.setFillColor(HexColor(color)); cv.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
    {'left': cv.drawString, 'right': cv.drawRightString, 'center': cv.drawCentredString}[align](x, y, s)

def stroke(cv, color, width, dash=()):
    cv.setStrokeColor(HexColor(color)); cv.setLineWidth(width); cv.setDash(list(dash), 0)

def polyline(cv, points):
    path = cv.beginPath(); path.moveTo(*points[0])
    for xy in points[1:]: path.lineTo(*xy)
    cv.drawPath(path)

def render(name, draw):
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / (name + '.pdf'); cv = Canvas(str(pdf), pagesize=(WIDTH, HEIGHT), invariant=1)
    cv.setTitle({'curve': 'Mean training and validation cross-entropy', 'pairs': 'Paired test cross-entropy by training seed'}[name])
    cv.setFillColor(HexColor('#ffffff')); cv.rect(0, 0, WIDTH, HEIGHT, stroke=0, fill=1)
    draw(cv); cv.save()
    doc = pdfium.PdfDocument(pdf); page = doc[0]
    bitmap = page.render(scale=300 / 72); bitmap.to_pil().save(OUT / (name + '.png'), dpi=(300, 300))
    bitmap.close(); page.close(); doc.close()

def axes(cv, left, right, lower, upper, xticks, yticks, xfn, yfn):
    for value, display in yticks:
        y = yfn(value); stroke(cv, '#DDDDDD', .38); cv.line(left, y, right, y)
        label(cv, left-4, y-2.6, display, 7.5, 'right')
    stroke(cv, GREY, .57); cv.line(left, lower, right, lower); cv.line(left, lower, left, upper)
    for value, display in xticks:
        x = xfn(value); cv.line(x, lower, x, lower-2.8); label(cv, x, lower-11, display, 7.5, 'center')

def curves(cv):
    groups=defaultdict(list)
    for row in read('synthetic/learning_curves.csv'):
        if row['method'] in METHODS:
            groups[row['method'], int(row['epoch'])].append((float(row['train_ce']),float(row['val_ce'])))
    epochs=sorted({e for _, e in groups}); assert len(epochs)==60 and all(len(v)==8 for v in groups.values())
    for j, (left, right, low, ticks, title) in enumerate([(28,225,.18,[.2,.3,.4,.65,1,1.5],'A   Training'),(261,458,.47,[.5,.65,.8,1,1.5],'B   Validation')]):
        bottom, top = 47,158
        xfn=lambda e:left+(right-left)*(e-1)/(epochs[-1]-1)
        yfn=lambda v:bottom+(top-bottom)*math.log(v/low)/math.log(1.57/low)
        label(cv,left,181,title,10,bold=True)
        label(cv,left,168,'Mean cross-entropy (nats, log scale)',8,color=GREY)
        axes(cv,left,right,bottom,top,[(e,str(e)) for e in [1,15,30,45,60]],[(v,str(v)) for v in ticks],xfn,yfn)
        if j==0:
            y=yfn(.65);stroke(cv,'#666666',.65,[2.2,2.3]);cv.line(left,y,right,y)
            label(cv,right-2,y+3,'0.65 target',7.4,'right',GREY)
        for m,(color,dash) in METHODS.items():
            pts=[(xfn(e),yfn(mean(v[j] for v in groups[m,e]))) for e in epochs]
            stroke(cv,color,1.25,dash);polyline(cv,pts)
        label(cv,(left+right)/2,22,'Epoch',8.2,'center')
    x=16
    for m,(color,dash) in METHODS.items():
        stroke(cv,color,1.5,dash); cv.line(x,8.8,x+14,8.8); label(cv,x+17,6,m,7.9)
        x+=17+cv.stringWidth(m,'Helvetica',7.9)+11

def mark(cv, x, y, gate):
    col = '#A64700' if gate else '#006598';stroke(cv,col,1.1)
    if gate:
        cv.setFillColor(HexColor('#FFFFFF'));p=cv.beginPath();p.moveTo(x,y+2.5);p.lineTo(x+2.5,y);p.lineTo(x,y-2.5);p.lineTo(x-2.5,y);p.close();cv.drawPath(p,fill=1,stroke=1)
    else:
        cv.setFillColor(HexColor(col));cv.circle(x,y,2.1,fill=1,stroke=0)

def pairs(cv):
    syn={int(r['seed']):(float(r['avg20_test_ce'])-float(r['last_test_ce']),float(r['selected_test_ce'])-float(r['last_test_ce'])) for r in read('synthetic/gate_by_seed.csv')}
    runs=defaultdict(dict)
    for r in read('digits/raw.csv'):runs[int(r['seed'])][r['readout']]=float(r['test_ce'])
    digits={s:(row['tail20']-row['last'],row['gate']-row['last']) for s,row in runs.items()}
    for left,right,rows,title in [(27,226,syn,'A   Synthetic classification'),(261,460,digits,'B   UCI Optical Digits')]:
        seeds=sorted(rows); assert len(seeds)==8
        bottom,top=48,156
        xfn=lambda s:left+(right-left)*(s-seeds[0]+.5)/len(seeds)
        yfn=lambda v:bottom+(top-bottom)*(v+20.5)/24.5
        label(cv,left,181,title,10,bold=True)
        label(cv,left,168,'Test CE change from last (millinats)',8,color=GREY)
        axes(cv,left,right,bottom,top,[(s,str(s)) for s in seeds],[(v,str(v)) for v in [-20,-15,-10,-5,0]],xfn,yfn)
        stroke(cv,'#707070',.8,[3,2]);cv.line(left,yfn(0),right,yfn(0))
        for seed in seeds:
            a,b=rows[seed];x=xfn(seed)
            stroke(cv,'#9E9E9E',.65);cv.line(x-2.7,yfn(1000*a),x+2.7,yfn(1000*b))
            mark(cv,x-2.7,yfn(1000*a),False);mark(cv,x+2.7,yfn(1000*b),True)
        label(cv,(left+right)/2,22,'Training seed',8.2,'center')
    mark(cv,75,8.6,False);label(cv,82,5.8,'Fixed 20-epoch average',8)
    mark(cv,195,8.6,True);label(cv,202,5.8,'Validation-gated average',8)
    stroke(cv,'#707070',.75,[3,2]);cv.line(312,8.5,323,8.5);label(cv,329,5.8,'Last checkpoint',8)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA, help='output root from reproduce.py')
    parser.add_argument('--out', type=Path, help='figure directory (default: figures/ beneath the data root)')
    args = parser.parse_args()
    DATA = args.data.resolve()
    OUT = args.out.resolve() if args.out else DATA / 'figures'
    render('curve', curves)
    render('pairs', pairs)
