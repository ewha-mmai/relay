"""AV1 decoding adapter for the native OmniVinci OpenCV sampling path."""

import importlib
from types import SimpleNamespace

import av
import cv2


def install_av1_decoder(processor):
    media = importlib.import_module(
        type(processor).__module__.rsplit(".", 1)[0] + ".media"
    )
    native_capture = cv2.VideoCapture

    class AV1Capture:
        def __init__(self, path):
            self.path = path
            # Count decoded frames rather than trusting unreliable container metadata.
            with av.open(path) as source:
                stream = source.streams.video[0]
                self.fps = float(stream.average_rate)
                self.count = sum(1 for _ in source.decode(video=0))
            self.source = None
            self.cursor = -1
            self.position = 0

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return self.count
            if prop == cv2.CAP_PROP_FPS:
                return self.fps
            raise ValueError(f"Unsupported video property: {prop}")

        def set(self, prop, value):
            if prop != cv2.CAP_PROP_POS_FRAMES:
                raise ValueError(f"Unsupported seek property: {prop}")
            self.position = int(value)
            return True

        def grab(self):
            return 0 <= self.position < self.count

        def read(self):
            if not self.grab():
                return False, None
            if self.source is None or self.position <= self.cursor:
                self.release()
                self.source = av.open(self.path)
                self.frames = iter(self.source.decode(video=0))
                self.cursor = -1
            try:
                while self.cursor < self.position:
                    frame = next(self.frames)
                    self.cursor += 1
                return True, frame.to_ndarray(format="bgr24")
            except StopIteration:
                return False, None

        def release(self):
            if self.source is not None:
                self.source.close()
                self.source = None

        def __del__(self):
            self.release()

    def capture(path):
        with av.open(path) as source:
            is_av1 = source.streams.video[0].codec_context.name in (
                "av1",
                "libdav1d",
                "libaom-av1",
            )
        return AV1Capture(path) if is_av1 else native_capture(path)

    # Patch only OmniVinci's media module, leaving global OpenCV unchanged.
    media.cv2 = SimpleNamespace(
        **{name: getattr(cv2, name) for name in dir(cv2) if name != "VideoCapture"},
        VideoCapture=capture,
    )
    return media
