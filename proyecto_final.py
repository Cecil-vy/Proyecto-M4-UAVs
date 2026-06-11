import robomaster
from robomaster import robot
import time
import cv2 as cv2
import numpy as np

robomaster.config.LOCAL_IP_STR = "192.168.10.2"
robomaster.config.ROBOT_IP_STR = "192.168.10.1"

Kp_yaw      = 0.28
Kd_yaw      = 0.08
Kp_fwd      = 0.005
Kd_fwd      = 0.002
Kp_thr      = 0.18
Kd_thr      = 0.06

YAW_DEADBAND    = 15
THROTTLE_DEAD   = 15
FWD_CENTERED_PX = 40
TARGET_AREA     = 14000
AREA_HARD_MIN   = 18000
AREA_HARD_MAX   = 4000
MAX_THR_SATURATED = 120
RC_MIN_INTERVAL = 0.08
FRAME_SKIP      = 2

lower = np.array([100, 120,  50])
upper = np.array([130, 255, 255])

if __name__ == '__main__':
    tl_drone = robot.Drone()
    tl_drone.initialize()
    time.sleep(4)

    tl_flight  = tl_drone.flight
    tl_battery = tl_drone.battery
    print("Drone battery soc: {0}".format(tl_battery.get_battery()))
    time.sleep(1)

    tl_camera = tl_drone.camera
    tl_camera.start_video_stream(display=False)
    time.sleep(2)

    prev_error_yaw  = 0
    prev_error_fwd  = 0
    prev_error_thr  = 0
    prev_roll       = None
    prev_pitch      = None
    prev_throttle   = None
    prev_yaw        = None
    last_rc_time    = 0.0
    thr_saturated_frames = 0
    frame_count          = 0

    try:
        print("Taking off...")
        tl_flight.takeoff().wait_for_completed()
        time.sleep(2)
        print("Hovering — starting tracking loop.")

        while True:
            frame = tl_camera.read_cv2_image(strategy="newest", timeout=5)
            if frame is None:
                print("[WARN] Empty frame, skipping...")
                now = time.time()
                if now - last_rc_time >= RC_MIN_INTERVAL:
                    tl_flight.rc(0, 0, 0, 0)
                    last_rc_time = now
                continue

            frame_count += 1
            frame = cv2.resize(frame, (480, 360))

            if frame_count % FRAME_SKIP != 0:
                cv2.imshow("Camera", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            hsv      = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask     = cv2.inRange(hsv, lower, upper)
            contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                largest = max(contours, key=cv2.contourArea)

                if cv2.contourArea(largest) < 500:
                    print("[INFO] Contour too small, ignoring.")
                    tl_flight.rc(0, 0, 0, 0)
                    cv2.imshow("Camera", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                    continue

                x, y, w, h = cv2.boundingRect(largest)
                cx   = x + w // 2
                cy   = y + h // 2
                area = w * h

                error_yaw = cx - 240
                if abs(error_yaw) < YAW_DEADBAND:
                    error_yaw = 0
                d_yaw          = error_yaw - prev_error_yaw
                yaw_speed      = int(np.clip(Kp_yaw * error_yaw + Kd_yaw * d_yaw, -100, 100))
                prev_error_yaw = error_yaw

                error_thr = cy - 180
                if abs(error_thr) < THROTTLE_DEAD:
                    error_thr = 0
                d_thr     = error_thr - prev_error_thr
                thr_speed = int(np.clip(-(Kp_thr * error_thr + Kd_thr * d_thr), -50, 50))
                prev_error_thr = error_thr

                if abs(thr_speed) == 50:
                    thr_saturated_frames += 1
                    if thr_saturated_frames > MAX_THR_SATURATED:
                        print("[WARN] Throttle saturated too long — clamping")
                        thr_speed = 0
                else:
                    thr_saturated_frames = max(0, thr_saturated_frames - 2)

                if abs(error_yaw) < FWD_CENTERED_PX:
                    error_fwd = area - TARGET_AREA
                    d_fwd     = error_fwd - prev_error_fwd
                    fwd_speed = Kp_fwd * error_fwd + Kd_fwd * d_fwd

                    if area >= AREA_HARD_MIN:
                        print("[WARN] Emergency! Too close — backing off hard.")
                        fwd_speed = -30
                    else:
                        fwd_speed = int(np.clip(fwd_speed, -30, 30))

                    prev_error_fwd = error_fwd
                else:
                    fwd_speed = 0

                now = time.time()
                changed = (yaw_speed  != prev_yaw     or
                           -fwd_speed != prev_pitch    or
                           thr_speed  != prev_throttle or
                           0          != prev_roll)
                if changed and (now - last_rc_time) >= RC_MIN_INTERVAL:
                    tl_flight.rc(0, -fwd_speed, thr_speed, yaw_speed)
                    prev_roll, prev_pitch      = 0, -fwd_speed
                    prev_throttle, prev_yaw    = thr_speed, yaw_speed
                    last_rc_time               = now

                print(f"[TRACK] cx={cx} cy={cy} area={area} yaw={yaw_speed} thr={thr_speed} fwd={-fwd_speed}")

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 128, 0), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(frame, f"area={area}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"yaw={yaw_speed} thr={thr_speed} fwd={-fwd_speed}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            else:
                print("[INFO] Object not detected — searching...")
                now = time.time()
                if now - last_rc_time >= RC_MIN_INTERVAL:
                    tl_flight.rc(0, 0, 0, 20)
                    prev_roll, prev_pitch      = 0, 0
                    prev_throttle, prev_yaw    = 0, 20
                    last_rc_time               = now
                prev_error_yaw = 0
                prev_error_fwd = 0
                prev_error_thr = 0
                thr_saturated_frames = 0

            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("Remote stop — L A N D I N G ...")

    finally:
        print("Landing...")
        tl_flight.rc(0, 0, 0, 0)
        time.sleep(0.5)
        tl_flight.land().wait_for_completed()
        tl_camera.stop_video_stream()
        cv2.destroyAllWindows()
        tl_drone.close()
