import sys, re, json
import xml.etree.ElementTree as ET
NS = {'svg':'http://www.w3.org/2000/svg','xlink':'http://www.w3.org/1999/xlink'}
def parse_tf(s):
    # returns 2x3 affine (a,b,c,d,e,f)
    if not s: return (1,0,0,1,0,0)
    m = re.match(r'\s*(\w+)\(([^)]*)\)', s)
    v = [float(x) for x in re.split(r'[ ,]+', m.group(2).strip())]
    if m.group(1)=='translate': return (1,0,0,1,v[0],v[1] if len(v)>1 else 0)
    if m.group(1)=='matrix': return tuple(v)
    if m.group(1)=='scale': return (v[0],0,0,v[-1],0,0)
    raise ValueError(s)
def mul(A,B):
    a,b,c,d,e,f=A; a2,b2,c2,d2,e2,f2=B
    return (a*a2+c*b2, b*a2+d*b2, a*c2+c*d2, b*c2+d*d2, a*e2+c*f2+e, b*e2+d*f2+f)
def ap(T,x,y): a,b,c,d,e,f=T; return (a*x+c*y+e, b*x+d*y+f)
root = ET.parse(sys.argv[1]).getroot()
out=[]
def walk(el, T):
    T = mul(T, parse_tf(el.get('transform')))
    if el.tag.endswith('}g'):
        img = el.find('svg:image', NS); rect = el.find('svg:rect', NS); txt = el.find('svg:text', NS)
        if img is not None and rect is not None and txt is not None:
            href = img.get('{http://www.w3.org/1999/xlink}href')
            fn = re.search(r'(DSC\d+\.jpg)', href).group(1)
            Tr = mul(T, parse_tf(rect.get('transform')))
            cx = float(rect.get('x'))+float(rect.get('width'))/2; cy=float(rect.get('y'))+float(rect.get('height'))/2
            x,y = ap(Tr,cx,cy)
            label=' '.join(t.text for t in txt.iter() if t.text and t.text.strip())
            out.append(dict(file=fn,x=x,y=y,label=label)); return
    for ch in el: walk(ch, T)
walk(root,(1,0,0,1,0,0))
json.dump(out, open(sys.argv[2],'w'), indent=1)
for o in out: print(o)
