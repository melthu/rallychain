"""Frame-index check: the frames our tools read must equal ffmpeg's decode of the same frame number (select=eq(n,k)).
Covers eyeset/eyelabel/tn_export style sequential reads, and shows that cv2 seeking is wrong on these clips.
python reconstruction/test_frames.py <rallies.mp4> [k ...]"""
import sys, subprocess, numpy as np, cv2

def ffmpeg_frame(vid, k, w=1280, h=720):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', vid, '-vf', f'select=eq(n\\,{k})', '-vsync', '0', '-frames:v', '1',
                          '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3)

def seq_frames(vid, ks):
    cap = cv2.VideoCapture(vid); out = {}; k = 0; ks = set(ks)
    while len(out) < len(ks) and cap.grab():
        if k in ks: out[k] = cap.retrieve()[1]
        k += 1
    return out

if __name__ == '__main__':
    vid = sys.argv[1]; ks = [int(x) for x in sys.argv[2:]] or [100, 2093, 9321]
    S = seq_frames(vid, ks); cap = cv2.VideoCapture(vid); bad = 0
    for k in ks:
        ref = ffmpeg_frame(vid, k).astype(int); d_seq = np.abs(S[k].astype(int) - ref).mean()
        cap.set(cv2.CAP_PROP_POS_FRAMES, k); d_seek = np.abs(cap.read()[1].astype(int) - ref).mean()
        print(f'frame {k}: sequential diff {d_seq:.2f}  seek diff {d_seek:.2f}'); bad += int(d_seq > 3)
    print('SEQUENTIAL READ OK' if not bad else 'SEQUENTIAL READ MISMATCH'); sys.exit(int(bad > 0))
