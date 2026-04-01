from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
import io
import os
import tempfile

app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return send_file('index.html')

@app.route('/process', methods=['POST'])
def process():
    if 'video' not in request.files:
        return jsonify({'error': 'No video'}), 400

    video_file = request.files['video']
    fpc = int(request.form.get('fpc', 9))
    nc = int(request.form.get('nc', 1))
    mode = request.form.get('mode', 'inicio')
    hard_thresh = float(request.form.get('hard_thresh', 0.25))
    use_seq = request.form.get('use_seq', 'true') == 'true'
    frame_size = int(request.form.get('frame_size', 320))

    total_frames = fpc * nc

    # Save temp video
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    video_file.save(tmp.name)
    tmp.close()

    try:
        cap = cv2.VideoCapture(tmp.name)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_vid_frames / fps if fps > 0 else 0

        scan_start = int(total_vid_frames * 0.01)
        scan_end = int(total_vid_frames * 0.99)
        step = max(1, (scan_end - scan_start) // 600)

        # Scene detection
        scenes = []
        prev_hist = None
        scene_start = scan_start
        scene_type = 'cut'
        diff_history = []
        seq_accum = 0
        in_seq = False
        seq_window = 6
        seq_thresh = 0.08

        frame_idx = scan_start
        while frame_idx <= scan_end:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            small = cv2.resize(frame, (48, 48))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()

            if prev_hist is not None:
                diff = float(np.sum(np.abs(hist - prev_hist)))

                if diff > hard_thresh * 8:
                    scenes.append({'start': scene_start, 'end': frame_idx - step, 'type': scene_type})
                    scene_start = frame_idx
                    scene_type = 'cut'
                    seq_accum = 0
                    diff_history.clear()
                    in_seq = False
                elif use_seq:
                    diff_history.append(diff)
                    if len(diff_history) > seq_window:
                        diff_history.pop(0)
                    avg = sum(diff_history) / len(diff_history)
                    if avg > seq_thresh * 8 and not in_seq:
                        in_seq = True
                        seq_accum = 0
                    if in_seq:
                        seq_accum += diff
                        if seq_accum > seq_thresh * 8 * seq_window * 1.5:
                            mid = scene_start + int((frame_idx - scene_start) * 0.4)
                            scenes.append({'start': scene_start, 'end': mid, 'type': 'sequence'})
                            scene_start = mid
                            scene_type = 'sequence'
                            seq_accum = 0
                            in_seq = False
                            diff_history.clear()

            prev_hist = hist
            frame_idx += step

        scenes.append({'start': scene_start, 'end': scan_end, 'type': scene_type})

        # Select scenes
        selected = scenes.copy()
        if len(selected) > total_frames:
            s = len(selected) / total_frames
            selected = [scenes[round(i * s)] for i in range(total_frames)]
        else:
            while len(selected) < total_frames:
                li, ll = 0, 0
                for i, sc in enumerate(selected):
                    l = sc['end'] - sc['start']
                    if l > ll:
                        ll = l
                        li = i
                s = selected[li]
                mid = s['start'] + (s['end'] - s['start']) // 2
                selected[li:li+1] = [
                    {'start': s['start'], 'end': mid, 'type': s['type']},
                    {'start': mid, 'end': s['end'], 'type': s['type']}
                ]
            selected = selected[:total_frames]

        # Capture frames
        captured = []
        for scene in selected:
            if mode == 'inicio':
                target = min(scene['start'] + step * 2, scene['end'])
            else:
                # Best frame: pick sharpest
                samples = min(6, max(2, (scene['end'] - scene['start']) // step))
                best_score = -1
                best_frame_data = None
                for s in range(1, samples + 1):
                    t = scene['start'] + (scene['end'] - scene['start']) * s // (samples + 1)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, t)
                    ret, fr = cap.read()
                    if ret:
                        gray_fr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                        score = cv2.Laplacian(gray_fr, cv2.CV_64F).var()
                        if score > best_score:
                            best_score = score
                            best_frame_data = fr
                if best_frame_data is not None:
                    captured.append({'frame': best_frame_data, 'type': scene['type']})
                    continue
                target = scene['start'] + (scene['end'] - scene['start']) // 2

            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ret, fr = cap.read()
            if ret:
                captured.append({'frame': fr, 'type': scene['type']})

        cap.release()

        # Build collages
        layouts = {4:(2,2),6:(3,2),9:(3,3),12:(4,3),16:(4,4),20:(5,4)}
        collage_images = []

        for ci in range(nc):
            chunk = captured[ci*fpc:(ci+1)*fpc]
            if not chunk:
                continue

            cols, rows = layouts.get(len(chunk), (3, 3))
            gap = 4
            pad = 12

            resized = []
            for item in chunk:
                fr = item['frame']
                h, w = fr.shape[:2]
                new_w = frame_size
                new_h = int(h * new_w / w)
                fr_resized = cv2.resize(fr, (new_w, new_h))
                if item['type'] == 'sequence':
                    overlay = fr_resized.copy()
                    overlay[:, :] = (255, 200, 0)
                    fr_resized = cv2.addWeighted(fr_resized, 0.88, overlay, 0.12, 0)
                resized.append(fr_resized)

            fh = resized[0].shape[0]
            total_w = cols * frame_size + (cols-1)*gap + pad*2
            total_h = rows * fh + (rows-1)*gap + pad*2
            canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
            canvas[:] = (10, 10, 10)

            for i, fr in enumerate(resized):
                col = i % cols
                row = i // cols
                x = pad + col * (frame_size + gap)
                y = pad + row * (fh + gap)
                canvas[y:y+fh, x:x+frame_size] = fr

            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            buf = io.BytesIO()
            pil_img.save(buf, format='PNG')
            buf.seek(0)
            collage_images.append(buf.getvalue())

        # Return as multipart or zip
        import zipfile
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, 'w') as zf:
            for i, img_bytes in enumerate(collage_images):
                zf.writestr(f'collage-{i+1}.png', img_bytes)
        zip_buf.seek(0)

        return send_file(zip_buf, mimetype='application/zip', as_attachment=True, download_name='collages.zip')

    finally:
        os.unlink(tmp.name)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)