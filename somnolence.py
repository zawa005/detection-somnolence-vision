import time
import cv2
import mediapipe as mp
import numpy as np

# Indices standards MediaPipe Face Mesh (œil gauche, œil droit, bouche)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_OUTER = [61, 291, 0, 17, 13, 14]

EAR_THRESHOLD = 0.22
MAR_THRESHOLD = 0.65
CLOSED_FRAMES_LIMIT = 18
YAW_LIMIT = 28.0
PITCH_LIMIT = 22.0


def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def compute_ear(pts, idx):
    p1, p2, p3, p4, p5, p6 = [pts[i] for i in idx]
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4) + 1e-6)


def compute_mar(pts):
    left, right = pts[61], pts[291]
    top, bottom = pts[13], pts[14]
    return dist(top, bottom) / (dist(left, right) + 1e-6)


def estimate_head_pose(pts, w, h):
    model_points = np.array([
        (0.0, 0.0, 0.0),          # Nez (1)
        (0.0, -330.0, -65.0),      # Menton (152)
        (-225.0, 170.0, -135.0),   # Coin œil gauche (33)
        (225.0, 170.0, -135.0),    # Coin œil droit (263)
        (-150.0, -150.0, -125.0),  # Coin bouche gauche (61)
        (150.0, -150.0, -125.0),   # Coin bouche droit (291)
    ], dtype=np.float64)

    image_points = np.array([
        pts[1], pts[152], pts[33], pts[263], pts[61], pts[291]
    ], dtype=np.float64)

    focal_length = w
    camera_matrix = np.array([
        [focal_length, 0, w / 2],
        [0, focal_length, h / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    success, rvec, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, np.zeros((4, 1))
    )
    if not success:
        return 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, _ = angles[0], angles[1], angles[2]
    return yaw, pitch


def beep_alert():
    try:
        import winsound
        winsound.Beep(1400, 180)
    except Exception:
        print("\a", end="", flush=True)


def main():
    cap = cv2.VideoCapture(0)
    mp_face_mesh = mp.solutions.face_mesh

    closed_counter = 0
    yawn_counter = 0
    last_beep = 0.0

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        prev_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            status = "NORMAL"
            color = (0, 200, 0)
            ear_val = mar_val = yaw = pitch = 0.0

            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark
                pts = [(p.x * w, p.y * h) for p in lm]

                ear_val = 0.5 * (compute_ear(pts, LEFT_EYE) + compute_ear(pts, RIGHT_EYE))
                mar_val = compute_mar(pts)
                yaw, pitch = estimate_head_pose(pts, w, h)

                if ear_val < EAR_THRESHOLD:
                    closed_counter += 1
                else:
                    closed_counter = 0

                if mar_val > MAR_THRESHOLD:
                    yawn_counter += 1

                distracted = abs(yaw) > YAW_LIMIT or abs(pitch) > PITCH_LIMIT

                if closed_counter >= CLOSED_FRAMES_LIMIT:
                    status = "ALERTE: SOMNOLENCE"
                    color = (0, 0, 255)
                    if time.time() - last_beep > 1.0:
                        beep_alert()
                        last_beep = time.time()
                elif distracted:
                    status = "ATTENTION: REGARD DISTRAIT"
                    color = (0, 165, 255)
                elif mar_val > MAR_THRESHOLD:
                    status = "BAILLEMENT DETECTE"
                    color = (0, 220, 255)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(frame, f"Etat: {status}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, f"EAR: {ear_val:.2f} | MAR: {mar_val:.2f} | FPS: {fps:.1f}",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, f"Yaw: {yaw:.1f} | Pitch: {pitch:.1f}",
                        (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.imshow("Detection Somnolence - Vision Artificielle", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()