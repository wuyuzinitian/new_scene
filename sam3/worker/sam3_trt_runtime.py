"""Experimental fixed-shape TensorRT execution; never selected implicitly."""
from pathlib import Path

import numpy as np
import torch


class TensorRTDetector:
    def __init__(self, engine_path):
        import tensorrt as trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError("Could not deserialize TensorRT engine")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.buffers = {}
        self.inputs = []
        self.outputs = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(n < 0 for n in shape):
                raise ValueError("This runner requires fixed engine shapes")
            dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(name)))).dtype
            self.buffers[name] = torch.empty(shape, device="cuda", dtype=dtype)
            self.context.set_tensor_address(name, self.buffers[name].data_ptr())
            (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs).append(name)
        required = {"pred_masks", "pred_boxes", "pred_logits", "presence_logits"}
        if self.inputs != ["pixel_values"] or set(self.outputs) != required:
            raise ValueError("Engine does not implement the complete SAM3 instance contract")

    def __call__(self, pixels):
        target = self.buffers["pixel_values"]
        if tuple(pixels.shape) != tuple(target.shape):
            raise ValueError("Image tensor shape does not match engine")
        caller_stream = torch.cuda.current_stream()
        self.stream.wait_stream(caller_stream)
        with torch.cuda.stream(self.stream):
            target.copy_(pixels)
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
        caller_stream.wait_stream(self.stream)
        # Buffers are reused; consume them before the next invocation.
        return tuple(self.buffers[k] for k in ("pred_masks", "pred_boxes", "pred_logits", "presence_logits"))
