"""ОИИС ЛР4, Турич Д.А. Трекинг людей обученной моделью ЛР3."""
import argparse,csv,json,shutil,time
from collections import defaultdict
from pathlib import Path
import yaml

def configs(root):
    import ultralytics
    cfgs=Path(ultralytics.__file__).parent/'cfg/trackers'; out=root/'configs'; out.mkdir(exist_ok=True)
    result={}
    for tracker in ['botsort','bytetrack']:
        base=yaml.safe_load((cfgs/f'{tracker}.yaml').read_text())
        for tag,values in [('default',base),('tuned',{**base,'track_high_thresh':.18,'new_track_thresh':.18,'track_buffer':60})]:
            name=f'{tracker}_{tag}'; p=out/f'{name}.yaml'; p.write_text(yaml.safe_dump(values,sort_keys=False)); result[name]=p
    return result

def track(video,weights,cfg,out,device,imgsz,limit):
    import cv2
    from ultralytics import YOLO
    out.mkdir(parents=True,exist_ok=True); model=YOLO(str(weights)); cap=cv2.VideoCapture(str(video)); writer=None
    if not cap.isOpened(): raise RuntimeError(f'Видео не открывается: {video}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 25.; history=defaultdict(set); counts=[]; snapshots=[]; last_plot=None; start=time.perf_counter()
    try:
        with (out/'tracks.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['frame','track_id','confidence','x1','y1','x2','y2'])
            for frame_no in range(1,limit+1):
                ok,frame=cap.read()
                if not ok: break
                r=model.track(frame,persist=True,tracker=str(cfg),imgsz=imgsz,device=device,conf=.1,classes=[0],verbose=False)[0]
                b=r.boxes; n=0
                if b is not None and b.id is not None:
                    for tid,score,xy in zip(b.id.int().cpu().tolist(),b.conf.cpu().tolist(),b.xyxy.cpu().tolist()):
                        history[tid].add(frame_no); n+=1; w.writerow([frame_no,tid,round(score,5),*map(lambda q:round(q,2),xy)])
                counts.append(n); plotted=r.plot(); last_plot=plotted
                if writer is None:
                    h,ww=plotted.shape[:2]; writer=cv2.VideoWriter(str(out/'tracked.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(ww,h))
                    if not writer.isOpened(): raise RuntimeError('Не удалось создать видео')
                writer.write(plotted)
                if n>=2 and len(snapshots)<3 and (not snapshots or frame_no-snapshots[-1]>=20):
                    cv2.imwrite(str(out/f'frame_{frame_no:04}.jpg'),plotted); snapshots.append(frame_no)
                if frame_no%50==0: print(cfg.stem,frame_no,'кадров',flush=True)
    finally:
        cap.release()
        if writer is not None: writer.release()
    if not counts: raise RuntimeError('Нет кадров')
    if not snapshots: cv2.imwrite(str(out/'last_frame.jpg'),last_plot)
    lengths=[len(x) for x in history.values()]; n=len(counts)
    (out/'frame_counts.csv').write_text('frame,objects\n'+''.join(f'{i},{c}\n' for i,c in enumerate(counts,1)))
    row={'config':cfg.stem,'frames':n,'frames_with_tracks':sum(c>0 for c in counts),'multi_frames':sum(c>=2 for c in counts),'coverage_pct':100*sum(c>0 for c in counts)/n,'unique_ids':len(history),'mean_track_frames':sum(lengths)/len(lengths) if lengths else 0,'short_tracks_lt10':sum(x<10 for x in lengths),'processing_fps':n/max(time.perf_counter()-start,1e-9)}
    (out/'summary.json').write_text(json.dumps(row,indent=2)); return row

def run(root,video,weights,device='0',imgsz=320,limit=150):
    import matplotlib.pyplot as plt
    root=Path(root); root.mkdir(parents=True,exist_ok=True); rows=[]
    for name,cfg in configs(root).items():
        folder=root/name; row=track(video,weights,cfg,folder,device,imgsz,limit); rows.append(row); print(row,flush=True)
    (root/'comparison.json').write_text(json.dumps(rows,indent=2))
    with (root/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    fig,ax=plt.subplots(figsize=(10,4))
    for row in rows:
        with (root/row['config']/'frame_counts.csv').open() as f: counts=list(csv.DictReader(f))
        ax.plot([int(x['frame']) for x in counts],[int(x['objects']) for x in counts],label=row['config'])
    ax.set(xlabel='Кадр',ylabel='Число объектов',title='Сравнение числа активных треков'); ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(root/'objects_comparison.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,key,title in zip(axes.flat,['coverage_pct','unique_ids','mean_track_frames','processing_fps'],['Охват кадров, %','Уникальные ID','Средняя длительность, кадры','FPS']):
        ax.bar([r['config'] for r in rows],[r[key] for r in rows]); ax.set_title(title); ax.tick_params(axis='x',rotation=20,labelsize=8)
    fig.tight_layout(); fig.savefig(root/'tracker_metrics.png',dpi=150); plt.close(fig)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default='results4'); p.add_argument('--video',required=True); p.add_argument('--weights',required=True); p.add_argument('--device',default='0'); p.add_argument('--imgsz',type=int,default=320); p.add_argument('--limit',type=int,default=150); a=p.parse_args(); run(a.root,a.video,a.weights,a.device,a.imgsz,a.limit)
