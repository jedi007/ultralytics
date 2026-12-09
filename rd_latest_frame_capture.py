#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import threading
import time

import cv2


def open_rtsp_capture(rtsp_url, transport, decode_threads=1):
	"""打开 RTSP 流。

	Args:
		rtsp_url (str): RTSP 流地址。
		transport (str | None): RTSP 传输协议，常用 "tcp" 或 "udp"。
		decode_threads (int): 当前这路流使用的 FFmpeg 解码线程数，默认 1。

	Note:
		FFmpeg 的帧级多线程（FF_THREAD_FRAME）每多 1 个线程，解码输出大约多缓冲 1 帧。
		OpenCV 默认把 thread_count 设为 min(CPU 核数, 16)，线程越多缓冲帧越多；例如
		16 线程时约缓冲 15 帧，25/30fps 下就是 0.5~0.6 秒的额外延迟。这里默认
		decode_threads=1，即关闭帧级多线程，换取最低延迟。
		该参数通过 CAP_PROP_N_THREADS 只作用于当前 VideoCapture，不会影响同进程的
		其他流，也不会限制 YOLO/PyTorch 的线程数。如果 4K/H.265 单线程解码跟不上，
		可以改为 2 或 4（延迟会相应增加 1~3 帧），或改用子码流/硬件解码。
	"""
	if transport:
		os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = f'rtsp_transport;{transport}'

	cap = cv2.VideoCapture(
		rtsp_url,
		cv2.CAP_FFMPEG,
		[
			# 超时必须在打开时传入；打开后再 cap.set(...) 是无效的
			cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
			cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
			# 按路指定解码线程数；优先级高于环境变量 OPENCV_FFMPEG_THREADS
			cv2.CAP_PROP_N_THREADS, decode_threads,
		],
	)
	# 注意：CAP_PROP_BUFFERSIZE 对 OpenCV 的 FFmpeg 后端无效，不能用来降延迟
	return cap


class LatestFrameCapture:
	def __init__(self, rtsp_url, transport, decode_threads=1):
		# decode_threads 透传给 open_rtsp_capture：默认 1，用于低延迟实时预览
		self.cap = open_rtsp_capture(rtsp_url, transport, decode_threads)
		self.lock = threading.Lock()
		self.frame = None
		self.frame_id = 0
		self.running = False
		self.thread = None
		self.read_failed = False

	def start(self):
		if not self.cap.isOpened():
			return self
		self.running = True
		self.thread = threading.Thread(target=self._reader_loop, name='rtsp-latest-frame', daemon=True)
		self.thread.start()
		return self

	def _reader_loop(self):
		while self.running:
			ret, frame = self.cap.read()
			if not ret:
				self.read_failed = True
				self.running = False
				break

			with self.lock:
				self.frame = frame
				self.frame_id += 1

	def read(self, last_frame_id=None, timeout=1.0):
		deadline = time.perf_counter() + timeout
		while time.perf_counter() < deadline:
			with self.lock:
				if self.frame is not None and self.frame_id != last_frame_id:
					return True, self.frame.copy(), self.frame_id

			if not self.running:
				break

			time.sleep(0.001)

		with self.lock:
			if self.frame is not None:
				return True, self.frame.copy(), self.frame_id

		return False, None, last_frame_id

	def release(self):
		self.running = False
		if self.thread is not None and self.thread.is_alive():
			self.thread.join(timeout=1.0)
		self.cap.release()
