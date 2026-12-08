import torch
from torchcodec.decoders import VideoDecoder


def load_clip(path, frames=32, max_seconds=8):
    decoder = VideoDecoder(path, dimension_order="NCHW")
    metadata = decoder.metadata
    duration = metadata.duration_seconds
    if duration is not None and duration > max_seconds:
        raise ValueError(f"Видео длиннее {max_seconds} секунд")
    frame_count = metadata.num_frames
    if not frame_count:
        raise ValueError("Видео не содержит кадров")
    indices = torch.linspace(0, frame_count - 1, frames).long().tolist()
    clip = decoder.get_frames_at(indices).data
    return clip, {"fps": metadata.average_fps, "duration": duration}
