from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from pathlib import Path
c=Canvas(str(Path(__file__).with_name('pipeline.pdf')),pagesize=(250,174))
c.setTitle('TempCompass | Paired evaluation')
c.translate(0,174)
def line(points,arrow=False):
 c.setStrokeColor(HexColor('#405970'));c.setLineWidth(.8)
 for (x,y),(a,b) in zip(points,points[1:]): c.line(x,-y,a,-b)
 if arrow:
  c.line(a-2,3-b,a,-b);c.line(a+2,3-b,a,-b)
def box(x,y,w,h,head,sub='',bg='#eaf1f8',fg='#153654'):
 c.setFillColor(HexColor(bg));c.roundRect(x,-y-h,w,h,4,stroke=0,fill=1)
 c.setFillColor(HexColor(fg));c.setFont('Helvetica-Bold',8.6);c.drawCentredString(x+w/2,-y-(11 if sub else h/2+3),head)
 if sub:
  c.setFont('Helvetica',8);c.drawCentredString(x+w/2,-y-21,sub)
box(1,1,248,26,'TempCompass video  /  12 shared frames','One frame at the midpoint of each time interval')
for x,h,s,bg in [(40,'A   Full frames','12 images','#edf1f4'),(125,'B   Full + crops','12 + 48 images','#d6eee9'),(210,'C\u2032   Higher res.','12 full frames','#faead4')]:
 line([(125,27),(125,34),(x,34),(x,42)],True)
 box(x-39,43,78,27,h.replace('\u2032',"'"),s,bg)
 line([(x,70),(x,77),(125,77)])
line([(125,77),(125,85)],True)
box(1,86,248,27,'Qwen2.5-VL-7B-Instruct','Same question and options for each run','#173854','#ffffff')
line([(125,113),(125,120)],True)
box(1,121,248,17,'Predicted option vs. ground truth')
line([(125,138),(125,145)],True)
box(1,146,248,27,'Paired evaluation    B - A    /    B - C\u0027','Accuracy by category, visual tokens and latency','#d6eee9')
c.save()
