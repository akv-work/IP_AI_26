"""ОИИС ЛР3, Турич Д.А., вариант 1. YOLO11n / People Detection v10."""
import argparse, csv, json, random, shutil, zipfile, time
from pathlib import Path
import yaml

EXT={'.jpg','.jpeg','.png','.bmp','.webp'}
URL='https://universe.roboflow.com/leo-ueno/people-detection-o4rdr/dataset/10'

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def prepare(source,root,train_limit,val_limit):
    root=Path(root); dest=root/'data'; stats_path=root/'dataset_stats.json'
    if dest.exists(): shutil.rmtree(dest)
    source=Path(source)
    if source.is_file():
        raw=root/'raw'; raw.mkdir(exist_ok=True)
        with zipfile.ZipFile(source) as z:
            for i in z.infolist():
                if not (raw/i.filename).resolve().is_relative_to(raw.resolve()): raise ValueError('Unsafe ZIP path')
            z.extractall(raw)
        source=raw
    candidates=list(source.rglob('data.yaml'))
    if len(candidates)!=1: raise ValueError(f'Нужен один data.yaml, найдено {len(candidates)}')
    src=candidates[0].parent
    names=yaml.safe_load(candidates[0].read_text(encoding='utf-8-sig'))['names']
    names=list(names.values()) if isinstance(names,dict) else names
    if len(names)!=1 or str(names[0]).lower() not in {'person','people','human','pedestrian','persons'}: raise ValueError(f'Нужен один класс людей, найдено {names}')
    rng=random.Random(42); stats={}; sample=None
    for split,options,limit in [('train',['train'],train_limit),('val',['valid','val'],val_limit),('test',['test'],0)]:
        s=next((src/x for x in options if (src/x/'images').is_dir()),None)
        if s is None: raise FileNotFoundError(f'Нет раздела {split}')
        imgs=sorted(p for p in (s/'images').iterdir() if p.suffix.lower() in EXT)
        total=len(imgs)
        if limit and total>limit: imgs=sorted(rng.sample(imgs,limit))
        if not imgs: raise ValueError(f'Пустой раздел {split}')
        (dest/split/'images').mkdir(parents=True); (dest/split/'labels').mkdir()
        boxes=polys=missing=0
        for im in imgs:
            label=s/'labels'/(im.stem+'.txt'); lines=[]
            if not label.is_file(): missing+=1
            for line in (label.read_text(encoding='utf-8-sig').splitlines() if label.exists() else []):
                if not line.strip(): continue
                v=list(map(float,line.split())); cls=v[0]
                if cls!=0: raise ValueError(f'Неожиданный класс: {label}')
                if len(v)>5 and len(v)%2==1:
                    xx,yy=v[1::2],v[2::2]
                    if not all(0<=q<=1 for q in xx+yy): raise ValueError(str(label))
                    v=[0,(min(xx)+max(xx))/2,(min(yy)+max(yy))/2,max(xx)-min(xx),max(yy)-min(yy)]; polys+=1
                if len(v)!=5 or not (0<=v[1]<=1 and 0<=v[2]<=1 and 0<v[3]<=1 and 0<v[4]<=1): raise ValueError(f'Неверная разметка {label}: {v}')
                lines.append('0 '+' '.join(f'{q:.8f}' for q in v[1:])); boxes+=1
            target=dest/split/'images'/im.name; shutil.copyfile(im,target)
            (dest/split/'labels'/f'{im.stem}.txt').write_text('\n'.join(lines),encoding='utf-8')
            if sample is None and split=='train' and lines: sample=(target,lines)
        if not boxes: raise ValueError(f'Нет объектов в {split}')
        stats[split]={'original_images':total,'used_images':len(imgs),'boxes':boxes,'missing_labels_as_background':missing,'converted_polygons':polys}
    (dest/'data.yaml').write_text(yaml.safe_dump({'path':str(dest.resolve()),'train':'train/images','val':'val/images','test':'test/images','names':{0:str(names[0])}}),encoding='utf-8')
    dump(stats_path,{'source':URL,'seed':42,'splits':stats})
    if sample:
        from PIL import Image,ImageDraw
        im=Image.open(sample[0]).convert('RGB'); draw=ImageDraw.Draw(im); w,h=im.size
        for l in sample[1]:
            _,x,y,bw,bh=map(float,l.split()); draw.rectangle(((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h),outline='lime',width=3)
        im.thumbnail((1200,900)); im.save(root/'dataset_sample.jpg')
    print(json.dumps(stats,ensure_ascii=False,indent=2)); return dest/'data.yaml'

def train(root,backup,epochs=3,imgsz=320,batch=16,device='0'):
    from ultralytics import YOLO
    root=Path(root); backup=Path(backup); backup.mkdir(parents=True,exist_ok=True)
    run=root/'train'; last=run/'weights/last.pt'; best=run/'weights/best.pt'
    def sync(trainer=None):
        for rel in ['weights/last.pt','weights/best.pt','results.csv','args.yaml','results.png']:
            p=run/rel
            if p.is_file():
                dst=backup/rel; dst.parent.mkdir(parents=True,exist_ok=True); tmp=dst.with_suffix(dst.suffix+'.tmp'); shutil.copyfile(p,tmp); tmp.replace(dst)
    for rel in ['weights/last.pt','weights/best.pt','results.csv','args.yaml','results.png']:
        p=backup/rel
        if p.is_file() and not (run/rel).exists(): (run/rel).parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,run/rel)
    completed=0
    if (run/'results.csv').is_file():
        with (run/'results.csv').open() as f: completed=len(list(csv.DictReader(f)))
    if best.is_file() and completed>=epochs:
        print('Обучение уже завершено:',completed,'эпох.'); return best
    if last.is_file() and completed>0:
        print('Продолжаем с checkpoint:',last)
        model=YOLO(str(last)); model.add_callback('on_model_save',sync); model.train(resume=True,device=device)
    else:
        model=YOLO('yolo11n.pt'); model.add_callback('on_model_save',sync)
        model.train(data=str(root/'data/data.yaml'),epochs=epochs,imgsz=imgsz,batch=batch,device=device,workers=2 if device!='cpu' else 0,seed=42,cache=False,amp=device!='cpu',plots=True,project=str(root),name='train',exist_ok=True,save=True,save_period=1)
    sync()
    if not best.is_file(): raise FileNotFoundError(best)
    return best

def evaluate(root,imgsz=320,batch=16,device='0'):
    from ultralytics import YOLO
    root=Path(root); model=YOLO(str(root/'train/weights/best.pt'))
    metrics=model.val(data=str(root/'data/data.yaml'),split='test',imgsz=imgsz,batch=batch,device=device,workers=2 if device!='cpu' else 0,plots=True,project=str(root),name='test',exist_ok=True)
    values={'precision':float(metrics.box.mp),'recall':float(metrics.box.mr),'mAP50':float(metrics.box.map50),'mAP50-95':float(metrics.box.map)}
    dump(root/'metrics.json',values); print(json.dumps(values,indent=2)); return values

def predict(root,photos,imgsz=320,device='0'):
    from ultralytics import YOLO
    root=Path(root); model=YOLO(str(root/'train/weights/best.pt')); out=root/'predictions'; out.mkdir(exist_ok=True)
    rows=[]
    for p in sorted(Path(photos).iterdir()):
        if p.suffix.lower() not in EXT: continue
        r=model.predict(str(p),imgsz=imgsz,device=device,conf=.25,verbose=False)[0]
        target=out/(p.stem+'_detected.jpg'); r.save(filename=str(target)); rows.append({'image':p.name,'objects':len(r.boxes),'confidence':r.boxes.conf.cpu().tolist()})
    if not rows: raise ValueError('Нет внешних фото')
    dump(out/'detections.json',rows); print(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default='results3'); p.add_argument('--dataset',required=True); p.add_argument('--backup',default='checkpoints3'); p.add_argument('--photos',required=True); p.add_argument('--epochs',type=int,default=3); p.add_argument('--train-limit',type=int,default=600); p.add_argument('--val-limit',type=int,default=160); p.add_argument('--imgsz',type=int,default=320); p.add_argument('--batch',type=int,default=16); p.add_argument('--device',default='0'); a=p.parse_args(); root=Path(a.root).resolve(); root.mkdir(exist_ok=True,parents=True)
    prepare(a.dataset,root,a.train_limit,a.val_limit); train(root,a.backup,a.epochs,a.imgsz,a.batch,a.device); evaluate(root,a.imgsz,a.batch,a.device); predict(root,a.photos,a.imgsz,a.device)
