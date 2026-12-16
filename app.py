from __future__ import annotations

import os
import sys
import tempfile

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from seat_monitor import SeatMonitor  # noqa: E402

st.set_page_config(page_title="自习室座位状态识别", layout="wide")
st.title("基于 YOLO 的自习室座位状态识别")
st.caption("空座 / 有人 / 物品占座 三状态识别与实时空位统计")

with st.sidebar:
    st.header("参数配置")
    config_path = st.text_input("配置文件", value="config/seats.yaml")
    weights = st.text_input("模型权重", value="yolov8n.pt")
    conf = st.slider("置信度阈值", 0.05, 0.90, 0.25, 0.05)
    st.markdown("首次运行会自动下载 `yolov8n.pt`（约 6 MB）。")


@st.cache_resource(show_spinner=True)
def load_monitor(config_path: str, weights: str, conf: float):
    return SeatMonitor(config_path=config_path, weights=weights, conf=conf)


monitor = load_monitor(config_path, weights, conf)

tab_image, tab_camera, tab_video = st.tabs(["上传图片", "摄像头拍照", "上传视频"])


def show_result(frame_bgr, caption="识别结果"):
    annotated, states, counts = monitor.process(frame_bgr)
    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    st.image(rgb, caption=caption, use_column_width=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("座位总数", len(states))
    c2.metric("空座", counts["EMPTY"])
    c3.metric("有人", counts["PERSON"])
    c4.metric("物品占座", counts["OBJECT"])
    success, buffer = cv2.imencode(".jpg", annotated)
    if success:
        st.download_button(
            "下载标注图片",
            data=buffer.tobytes(),
            file_name="seat_result.jpg",
            mime="image/jpeg",
        )


with tab_image:
    uploaded = st.file_uploader("选择自习室图片", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        data = np.frombuffer(uploaded.read(), np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            st.error("图片解码失败，请更换文件。")
        else:
            show_result(frame, "图片识别结果")

with tab_camera:
    shot = st.camera_input("对准自习室座位后拍照")
    if shot is not None:
        data = np.frombuffer(shot.getvalue(), np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        show_result(frame, "摄像头拍照识别结果")

with tab_video:
    video = st.file_uploader("选择自习室视频（mp4）", type=["mp4", "avi", "mov"])
    if video is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(video.read())
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        os.unlink(tmp.name)
        if not frames:
            st.error("视频读取失败。")
        else:
            idx = st.slider("选择要查看的帧", 0, len(frames) - 1, 0)
            show_result(frames[idx], f"视频第 {idx} 帧识别结果")
            st.info("连续实时视频请运行：python cli.py --source video --path your_video.mp4 --show")
