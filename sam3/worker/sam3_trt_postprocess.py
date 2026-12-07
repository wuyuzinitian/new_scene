"""Decode fixed-prompt TensorRT detector outputs into the deployment contract."""
import numpy as np
import torch


def decode(outputs, shape, prompts, confidence_threshold=0.5,
           mask_threshold=0.5, min_mask_area=100):
    masks, boxes, logits, presence = outputs
    scores = logits.sigmoid() * presence.sigmoid()
    all_masks, all_boxes, all_scores, all_prompts = [], [], [], []
    for i, prompt in enumerate(prompts):
        keep = scores[i] > confidence_threshold
        resized = torch.nn.functional.interpolate(
            masks[i, keep, None].float(), shape, mode="bilinear",
            align_corners=False).sigmoid()[:, 0] > mask_threshold
        area = resized.flatten(1).sum(1) >= min_mask_area
        all_masks.append(resized[area].cpu().numpy())
        scale = boxes.new_tensor([shape[1], shape[0], shape[1], shape[0]])
        all_boxes.append((boxes[i, keep][area] * scale).float().cpu().numpy())
        all_scores.append(scores[i, keep][area].float().cpu().numpy())
        all_prompts.extend([prompt] * int(area.sum()))
    return {"masks": np.concatenate(all_masks), "boxes_xyxy": np.concatenate(all_boxes),
            "scores": np.concatenate(all_scores), "prompts": np.asarray(all_prompts),
            "confidence_threshold": np.asarray(confidence_threshold, dtype=np.float32)}
