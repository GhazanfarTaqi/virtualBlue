import asyncio
import random
import fractions

import cv2
import numpy as np

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

import uvicorn

from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
HOST         = "0.0.0.0"
PORT         = 8000
TARGET_FPS   = 15
CAMERA_INDEX = 0
FRAME_WIDTH  = 480    # reduced from 640 — cuts bandwidth ~44%, still clear on phone
FRAME_HEIGHT = 360    # reduced from 480

# ─────────────────────────────────────────────────────────────────────────────
# ROBOT STATE
# ─────────────────────────────────────────────────────────────────────────────
robot_state = {
    "battery":      95.0,
    "temp":         38.0,
    "mode":         "Standby",
    "status":       "Online",
    "last_command": "None",
}

# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# SHARED CAMERA — single OpenCV capture reused by both /frame and WebRTC
# ─────────────────────────────────────────────────────────────────────────────
_cap = None

def get_camera() -> cv2.VideoCapture:
    global _cap
    if _cap is None or not _cap.isOpened():
        _cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        _cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        _cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        _cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)
    return _cap

def make_dummy_frame(counter: int = 0) -> np.ndarray:
    """Animated dummy frame when no webcam is available."""
    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    line_y = (counter * 4) % FRAME_HEIGHT
    cv2.line(frame, (0, line_y), (FRAME_WIDTH, line_y), (0, 191, 255), 1)
    for x in range(0, FRAME_WIDTH, 60):
        cv2.line(frame, (x, 0), (x, FRAME_HEIGHT), (20, 40, 60), 1)
    for y in range(0, FRAME_HEIGHT, 60):
        cv2.line(frame, (0, y), (FRAME_WIDTH, y), (20, 40, 60), 1)
    cv2.rectangle(frame, (220, 160), (420, 380), (0, 229, 160), 2)
    cv2.putText(frame, "PERSON 0.92", (222, 153),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 229, 160), 1)
    cv2.putText(frame, "BLUE VIRTUAL FEED", (170, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 191, 255), 1)
    cv2.putText(frame, f"mode: {robot_state['mode']}  battery: {robot_state['battery']:.1f}%",
                (10, FRAME_HEIGHT - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 120, 160), 1)
    return frame

_frame_counter = 0

# ─────────────────────────────────────────────────────────────────────────────
# /frame  — single JPEG snapshot, polled by the app at 15 FPS
# Much simpler than WebRTC and works in Expo Go with no native modules
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/frame")
async def get_frame():
    global _frame_counter
    _frame_counter += 1

    cap = get_camera()
    if cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            frame = make_dummy_frame(_frame_counter)
    else:
        frame = make_dummy_frame(_frame_counter)

    # FIX: Combine parameters into a single flat list
    # The list should look like [Key, Value, Key, Value]
    encode_param = [
        cv2.IMWRITE_JPEG_QUALITY, 60,
        cv2.IMWRITE_JPEG_OPTIMIZE, 1
    ]

    success, jpeg = cv2.imencode('.jpg', frame, encode_param)

    if not success:
        return JSONResponse(status_code=500, content={"error": "Image encoding failed"})

    return Response(
        content=jpeg.tobytes(),
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
        },
    )

# ─────────────────────────────────────────────────────────────────────────────
# /health
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status":       "ok",
        "fps_cap":      TARGET_FPS,
        "robot_state":  robot_state,
    }

# ─────────────────────────────────────────────────────────────────────────────
# WEBRTC CAMERA TRACK  (kept for when you switch to dev build later)
# ─────────────────────────────────────────────────────────────────────────────
class DummyCameraTrack(VideoStreamTrack):
    kind = "video"

    def __init__(self):
        super().__init__()
        self._counter = 0

    async def recv(self) -> VideoFrame:
        pts, time_base = await self.next_timestamp()
        await asyncio.sleep(1.0 / TARGET_FPS)
        self._counter += 1

        cap = get_camera()
        if cap.isOpened():
            ret, bgr = cap.read()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ret else \
                  cv2.cvtColor(make_dummy_frame(self._counter), cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(make_dummy_frame(self._counter), cv2.COLOR_BGR2RGB)

        vf           = VideoFrame.from_ndarray(rgb, format="rgb24")
        vf.pts       = pts
        vf.time_base = fractions.Fraction(1, 90000)
        return vf

webrtc_pcs: set[RTCPeerConnection] = set()

@app.post("/offer")
async def webrtc_offer(request: Request):
    try:
        params    = await request.json()
        sdp_offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
        pc        = RTCPeerConnection()
        webrtc_pcs.add(pc)

        @pc.on("connectionstatechange")
        async def on_state():
            print(f"[WebRTC] State → {pc.connectionState}")
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await pc.close()
                webrtc_pcs.discard(pc)

        pc.addTrack(DummyCameraTrack())
        await pc.setRemoteDescription(sdp_offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return JSONResponse({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})

    except Exception as e:
        print(f"[WebRTC] ERROR: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

# ─────────────────────────────────────────────────────────────────────────────
# WEBSOCKET — TELEMETRY + COMMANDS
# ─────────────────────────────────────────────────────────────────────────────
@app.websocket("/ws/robot")
async def robot_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("[WS] App connected")

    async def send_telemetry():
        while True:
            robot_state["battery"] = max(0.0, round(robot_state["battery"] - 0.01, 2))
            robot_state["temp"]    = round(random.uniform(40.0, 45.0), 1)

            await websocket.send_json({
                "type": "telemetry",
                "payload": {
                    "vitals": dict(robot_state),
                    "detections": [
                        {
                            "label": "Person",
                            "conf":  round(random.uniform(0.88, 0.97), 2),
                            "bbox":  [100, 200, 50, 80],
                            "pos":   random.choice(["LEFT", "CENTER", "RIGHT"]),
                        }
                    ],
                },
            })
            await asyncio.sleep(1)

    async def receive_commands():
        while True:
            data = await websocket.receive_json()
            cmd  = data.get("type", "")

            if cmd == "MOVE":
                robot_state["last_command"] = f"MOVE x={data.get('x',0)} y={data.get('y',0)}"
                print(f"[CMD] Drive    → x={data.get('x',0):.2f}  y={data.get('y',0):.2f}")

            elif cmd == "SET_MODE":
                robot_state["mode"] = data["mode"]
                print(f"[CMD] Mode     → {data['mode']}")

            elif cmd == "VOICE":
                print(f"[CMD] Voice    → \"{data.get('text', '')}\"")

            elif cmd == "WAYPOINT":
                print(f"[CMD] Waypoint → X={data.get('x',0):.3f}  Y={data.get('y',0):.3f}")

            elif cmd == "PING":
                await websocket.send_json({"type": "PONG"})

            elif cmd == "DISCONNECT":
                print("[WS]  Safety shutdown.")
                break

            else:
                print(f"[CMD] Unknown  → {data}")

    try:
        await asyncio.gather(send_telemetry(), receive_commands())
    except WebSocketDisconnect:
        print("[WS]  App disconnected — emergency brake engaged.")
    except Exception as e:
        print(f"[WS]  Error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print()
    print("=" * 55)
    print("  BLUE Virtual Robot Server (Windows)")
    print("=" * 55)
    print(f"  Health   →  http://YOUR_PC_IP:{PORT}/health")
    print(f"  Frame    →  http://YOUR_PC_IP:{PORT}/frame")
    print(f"  WebSocket→  ws://YOUR_PC_IP:{PORT}/ws/robot")
    print(f"  WebRTC   →  http://YOUR_PC_IP:{PORT}/offer")
    print()
    print("  Find your IP: ipconfig → IPv4 Address")
    print("=" * 55)
    print()
    uvicorn.run(app, host=HOST, port=PORT)