"""Crime Guard AI detection pipeline.

Usage (env vars, as called by app.py):
    INPUT_VIDEO=in.mp4 OUTPUT_VIDEO=out.mp4 EVIDENCE_DIR=evidence python main.py

Writes the annotated H.264 video, evidence crops, and a run summary JSON next to the video.
"""

import json
import os
import shutil
import subprocess
import sys
import time

import cv2

GUN_MODEL_PATH = "models/best.pt"
VEHICLE_MODEL_PATH = "models/vehicle_detection.pt"
PLATE_MODEL_PATH = "models/license_plate.pt"
PERSON_MODEL_PATH = "models/yolov8n.pt"  # COCO model; only class 0 (person) is used

PERSON_CONF = 0.5
GUN_CONF = 0.4
VEHICLE_CONF = 0.4
PLATE_CONF = 0.4

MAX_GUN_AREA_RATIO = 0.10  # gun bbox can't exceed 10% of frame
MIN_GUN_AREA_PX = 100      # ignore tiny noise detections

ARMED_IOU = 0.05           # person ∩ gun
GETAWAY_IOU = 0.1          # armed person ∩ vehicle
PLATE_IN_VEHICLE_IOU = 0.2

PLATE_CROP_PAD = 10


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection
    if union <= 0:
        return 0.0

    return intersection / union


def is_valid_gun_box(box, frame_area):
    x1, y1, x2, y2 = box
    box_area = (x2 - x1) * (y2 - y1)
    if box_area > frame_area * MAX_GUN_AREA_RATIO:
        return False
    if box_area < MIN_GUN_AREA_PX:
        return False
    return True


def load_models():
    from ultralytics import YOLO

    print("Loading models...")
    models = {
        "person": YOLO(PERSON_MODEL_PATH),
        "gun": YOLO(GUN_MODEL_PATH),
        "vehicle": YOLO(VEHICLE_MODEL_PATH),
        "plate": YOLO(PLATE_MODEL_PATH),
    }
    print("Models loaded")
    return models


def written_codec(path):
    probe = cv2.VideoCapture(path)
    code = int(probe.get(cv2.CAP_PROP_FOURCC))
    probe.release()
    return "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).lower()


def finalize_video(raw_output, output_video):
    """Browsers only play H.264. OpenCV builds differ per OS (macOS has H.264 built in, many
    Windows/Linux pip builds don't), and VideoWriter.isOpened() doesn't tell you which codec was
    really used, so check the written file and re-encode with imageio-ffmpeg's bundled ffmpeg if needed."""
    codec = written_codec(raw_output)
    if codec in ("avc1", "h264"):
        os.replace(raw_output, output_video)
        return

    print(f"Output codec is '{codec}' (not browser playable), re-encoding to H.264...")
    try:
        import imageio_ffmpeg

        result = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", raw_output,
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output_video]
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg exited with code {result.returncode}")
        os.remove(raw_output)
        print("Re-encoded output to H.264")
    except Exception as e:
        print(f"WARNING: H.264 re-encode failed ({e}); output may not play in the browser")
        os.replace(raw_output, output_video)


def draw_label(img, text, org, scale, color, thickness):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def process_video(input_video, output_video, evidence_dir, models):
    os.makedirs(evidence_dir, exist_ok=True)

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open input video: {input_video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = round(cap.get(cv2.CAP_PROP_FPS)) or 25

    raw_output = os.path.splitext(output_video)[0] + "_raw.mp4"
    out = cv2.VideoWriter(raw_output, cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height))
    if not out.isOpened():
        print("avc1 codec unavailable, falling back to mp4v")
        out = cv2.VideoWriter(raw_output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0

    print(f"Video info: {width}x{height} | {fps} FPS | {total_frames} frames | {duration_sec:.1f}s duration")
    print("-" * 60)

    stats = {
        "persons_detected": 0,
        "guns_detected": 0,
        "vehicles_detected": 0,
        "plates_detected": 0,
        "armed_persons": 0,
        "evidence_saved": 0,
        "threat_frames": 0,
    }

    def save_evidence(name, crop):
        if crop.size == 0:
            return False
        cv2.imwrite(os.path.join(evidence_dir, name), crop)
        stats["evidence_saved"] += 1
        return True

    start_time = time.time()
    frame_area = width * height

    # Once a track ID is seen holding a gun it stays flagged for the rest of the video
    armed_person_ids = set()
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        annotated = frame.copy()
        frame_has_threat = False

        if frame_id % 10 == 0 or frame_id == 1:
            elapsed = time.time() - start_time
            progress = (frame_id / total_frames * 100) if total_frames > 0 else 0
            eta_sec = (elapsed / frame_id) * (total_frames - frame_id)
            print(
                f"Frame {frame_id:>5}/{total_frames} "
                f"({progress:5.1f}%) | "
                f"Elapsed: {elapsed:6.1f}s | "
                f"ETA: {eta_sec:6.1f}s | "
                f"Armed: {stats['armed_persons']:>3} | "
                f"Evidence: {stats['evidence_saved']:>3}"
            )

        # Persons + tracking
        person_boxes = []
        person_track_ids = []
        person_results = models["person"].track(
            frame, persist=True, classes=[0], conf=PERSON_CONF, verbose=False
        )
        if person_results[0].boxes is not None:
            for box in person_results[0].boxes:
                if box.id is None:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                person_boxes.append([x1, y1, x2, y2])
                person_track_ids.append(int(box.id[0]))
        stats["persons_detected"] += len(person_boxes)

        # Guns
        gun_boxes = []
        gun_results = models["gun"](frame, conf=GUN_CONF, verbose=False)
        if gun_results[0].boxes is not None:
            for box in gun_results[0].boxes:
                gbox = list(map(int, box.xyxy[0]))
                if not is_valid_gun_box(gbox, frame_area):
                    continue
                gun_boxes.append(gbox)
                x1, y1, x2, y2 = gbox
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 5)
                draw_label(annotated, "Gun", (x1, y1 - 10), 0.6, (0, 0, 255), 2)
        stats["guns_detected"] += len(gun_boxes)

        # Vehicles
        vehicle_boxes = []
        vehicle_results = models["vehicle"](frame, conf=VEHICLE_CONF, verbose=False)
        if vehicle_results[0].boxes is not None:
            for box in vehicle_results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                vehicle_boxes.append([x1, y1, x2, y2])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 5)
        stats["vehicles_detected"] += len(vehicle_boxes)
        for x1, y1, _x2, _y2 in vehicle_boxes:
            draw_label(annotated, "Vehicle", (x1, y1 - 10), 0.6, (255, 0, 0), 2)

        # Plates: only searched inside (padded) vehicle crops, then mapped back to frame coords
        plate_boxes = []
        for vx1, vy1, vx2, vy2 in vehicle_boxes:
            crop_x1 = max(0, vx1 - PLATE_CROP_PAD)
            crop_y1 = max(0, vy1 - PLATE_CROP_PAD)
            crop_x2 = min(width, vx2 + PLATE_CROP_PAD)
            crop_y2 = min(height, vy2 + PLATE_CROP_PAD)
            vehicle_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            if vehicle_crop.size == 0:
                continue

            plate_results = models["plate"](vehicle_crop, conf=PLATE_CONF, verbose=False)
            if plate_results[0].boxes is not None:
                for box in plate_results[0].boxes:
                    px1, py1, px2, py2 = map(int, box.xyxy[0])
                    px1 += crop_x1
                    py1 += crop_y1
                    px2 += crop_x1
                    py2 += crop_y1
                    plate_boxes.append([px1, py1, px2, py2])
                    cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 255, 255), 2)
                    draw_label(annotated, "Plate", (px1, py1 - 10), 0.6, (0, 255, 255), 2)
        stats["plates_detected"] += len(plate_boxes)

        # Armed-person correlation + evidence
        for idx, pbox in enumerate(person_boxes):
            px1, py1, px2, py2 = pbox
            track_id = person_track_ids[idx]

            holding_gun_now = any(calculate_iou(pbox, g) > ARMED_IOU for g in gun_boxes)
            if holding_gun_now:
                armed_person_ids.add(track_id)
                stats["armed_persons"] += 1

            is_armed = track_id in armed_person_ids
            if is_armed:
                frame_has_threat = True

            color = (0, 0, 255) if is_armed else (0, 255, 0)
            cv2.rectangle(annotated, (px1, py1), (px2, py2), color, 3)
            label = f"Person {track_id}" + (" [ARMED]" if is_armed else "")
            text_color = (0, 0, 255) if is_armed else (255, 255, 255)
            draw_label(annotated, label, (px1, py1 - 10), 0.7, text_color, 2)

            # Evidence only when the gun is seen this frame, not on every persistence frame
            if not holding_gun_now:
                continue

            save_evidence(f"person_id{track_id}_frame{frame_id}.jpg", frame[py1:py2, px1:px2])
            print(f"  THREAT  — Frame {frame_id} | Person ID {track_id} armed | Evidence saved")

            for vehicle_box in vehicle_boxes:
                if calculate_iou(pbox, vehicle_box) <= GETAWAY_IOU:
                    continue
                vx1, vy1, vx2, vy2 = vehicle_box
                save_evidence(f"vehicle_id{track_id}_frame{frame_id}.jpg", frame[vy1:vy2, vx1:vx2])
                print(f"  VEHICLE — Frame {frame_id} | Linked to Person ID {track_id}")

                for plate_box in plate_boxes:
                    if calculate_iou(vehicle_box, plate_box) <= PLATE_IN_VEHICLE_IOU:
                        continue
                    ppx1, ppy1, ppx2, ppy2 = plate_box
                    save_evidence(f"plate_id{track_id}_frame{frame_id}.jpg", frame[ppy1:ppy2, ppx1:ppx2])
                    print(f"  PLATE   — Frame {frame_id} | Linked to Person ID {track_id}")

        if frame_has_threat:
            stats["threat_frames"] += 1

        # Getaway vehicles: recomputed every frame from current overlaps with armed persons
        getaway_vehicle_indices = set()
        for idx, pbox in enumerate(person_boxes):
            if person_track_ids[idx] not in armed_person_ids:
                continue
            for v_idx, vehicle_box in enumerate(vehicle_boxes):
                if calculate_iou(pbox, vehicle_box) > GETAWAY_IOU:
                    getaway_vehicle_indices.add(v_idx)

        for v_idx in getaway_vehicle_indices:
            gx1, gy1, gx2, gy2 = vehicle_boxes[v_idx]
            cv2.rectangle(annotated, (gx1, gy1), (gx2, gy2), (0, 0, 255), 5)
            label_text = "GETAWAY"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(annotated, (gx1, gy1 - th - 14), (gx1 + tw + 8, gy1), (0, 0, 0), -1)
            draw_label(annotated, label_text, (gx1 + 4, gy1 - 8), 0.8, (0, 0, 255), 2)

            if save_evidence(f"getaway_frame{frame_id}_v{v_idx}.jpg", frame[gy1:gy2, gx1:gx2]):
                print(f"  GETAWAY — Frame {frame_id} | Vehicle saved to evidence")
                for plate_box in plate_boxes:
                    if calculate_iou([gx1, gy1, gx2, gy2], plate_box) <= PLATE_IN_VEHICLE_IOU:
                        continue
                    ppx1, ppy1, ppx2, ppy2 = plate_box
                    if save_evidence(f"getaway_plate_frame{frame_id}_v{v_idx}.jpg", frame[ppy1:ppy2, ppx1:ppx2]):
                        print(f"  PLATE   — Frame {frame_id} | Getaway plate saved")

        # HUD
        hud_lines = [
            f"Frame : {frame_id}/{total_frames}",
            f"People: {len(person_boxes)}",
            f"Guns  : {len(gun_boxes)}",
            f"Veh.  : {len(vehicle_boxes)}",
            f"Plates: {len(plate_boxes)}",
            f"THREAT: {'YES' if frame_has_threat else 'no'}",
        ]
        hud_x, hud_y0, hud_dy = 10, 25, 22
        for i, line in enumerate(hud_lines):
            y = hud_y0 + i * hud_dy
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (hud_x - 4, y - th - 4), (hud_x + tw + 4, y + 4), (0, 0, 0), -1)
            color = (0, 0, 255) if ("THREAT" in line and frame_has_threat) else (0, 255, 0)
            cv2.putText(annotated, line, (hud_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

        out.write(annotated)

    cap.release()
    out.release()
    finalize_video(raw_output, output_video)

    total_time = time.time() - start_time
    stats.update({
        "frames_processed": frame_id,
        "fps_input": fps,
        "resolution": f"{width}x{height}",
        "processing_seconds": round(total_time, 2),
        "processing_fps": round(frame_id / max(total_time, 1e-6), 2),
        "output_codec": written_codec(output_video),
    })
    return stats


def print_report(stats, output_video, evidence_dir):
    frames = max(stats["frames_processed"], 1)
    print()
    print("=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Total frames processed : {stats['frames_processed']}")
    print(f"  Total time             : {stats['processing_seconds']:.1f}s  ({stats['processing_fps']:.1f} FPS)")
    print(f"  Output video           : {output_video}  (codec: {stats['output_codec']})")
    if os.path.exists(output_video):
        print(f"  File size              : {os.path.getsize(output_video) / (1024 * 1024):.2f} MB")
    print()
    print("DETECTION TOTALS (cumulative across all frames):")
    print(f"  Persons detected       : {stats['persons_detected']}")
    print(f"  Guns detected          : {stats['guns_detected']}")
    print(f"  Vehicles detected      : {stats['vehicles_detected']}")
    print(f"  Plates detected        : {stats['plates_detected']}")
    print()
    print("THREAT SUMMARY:")
    print(f"  Armed-person events    : {stats['armed_persons']}")
    print(f"  Threat frames          : {stats['threat_frames']}  ({stats['threat_frames'] / frames * 100:.1f}% of video)")
    print(f"  Evidence files saved   : {stats['evidence_saved']}")
    print(f"  Evidence directory     : {evidence_dir}/")
    if shutil.which("ffprobe"):
        print()
        print("FFPROBE:")
        subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,nb_frames,r_frame_rate,duration",
                        "-of", "default=noprint_wrappers=1", output_video])
    print("=" * 60)


def main():
    input_video = os.environ.get("INPUT_VIDEO", "test3.mp4")
    output_video = os.environ.get("OUTPUT_VIDEO", "output3.mp4")
    evidence_dir = os.environ.get("EVIDENCE_DIR", "evidence")

    models = load_models()
    try:
        stats = process_video(input_video, output_video, evidence_dir, models)
    except FileNotFoundError as e:
        sys.exit(f"ERROR: {e}")

    summary_path = os.path.splitext(output_video)[0] + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print_report(stats, output_video, evidence_dir)


if __name__ == "__main__":
    main()
