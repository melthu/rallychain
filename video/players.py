"""Player detection + 2D pose per frame (Ultralytics YOLO pose, COCO-17 keypoints).
Keeps people whose feet project inside the (extended) court; assigns near (y>480) / far (y<480) side.
Usage: python video/players.py VIDEO H.npy OUT.csv"""
import sys, numpy as np, pandas as pd, cv2
from ultralytics import YOLO
sys.path.insert(0, __import__('os').path.dirname(__file__))
from court import to_court

def run(video, H, out_csv, model='yolo11s-pose.pt', imgsz=1280, stride=1):
    m = YOLO(model); cap = cv2.VideoCapture(video); rows = []; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % stride == 0:
            r = m.predict(f, imgsz=imgsz, conf=0.2, classes=[0], verbose=False)[0]
            if r.keypoints is not None and len(r.boxes):
                kp = r.keypoints.data.cpu().numpy(); bx = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
                # feet = mean of visible ankles, else bbox bottom-centre
                for b, k, c in zip(bx, kp, cf):
                    ank = k[[15, 16]]; vis = ank[:, 2] > 0.4
                    fx, fy = (ank[vis, :2].mean(0) if vis.any() else ((b[0] + b[2]) / 2, b[3]))
                    cx, cy = to_court(H, np.array([fx]), np.array([fy]))
                    if not (-15 < cx[0] < 365 and 60 < cy[0] < 900): continue  # court + run-off; x<365 drops the service judge at the net post
                    rows.append(dict(frame=i, side='near' if cy[0] > 480 else 'far', conf=c, x1=b[0], y1=b[1], x2=b[2], y2=b[3],
                                     foot_x=fx, foot_y=fy, court_x=cx[0], court_y=cy[0],
                                     kp=';'.join(f'{a:.1f},{bb:.1f},{cc:.2f}' for a, bb, cc in k)))
        i += 1
    df = pd.DataFrame(rows)
    # one per side per frame: highest confidence x bbox area
    df['score'] = df.conf * (df.x2 - df.x1) * (df.y2 - df.y1)
    df = df.sort_values('score', ascending=False).drop_duplicates(['frame', 'side']).sort_values(['frame', 'side'])
    df.to_csv(out_csv, index=False); return df

if __name__ == '__main__':
    run(sys.argv[1], np.load(sys.argv[2]), sys.argv[3])
