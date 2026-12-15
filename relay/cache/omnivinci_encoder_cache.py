"""Encoder-only OmniVinci common cache, without VisionZip encoder keys."""

import json

import torch

from relay.runtime.omnivinci.adapter import PackedInput, save_packed, load_packed

REVISION = "7b3777b1c1f7c4e85f7bdef7b765dee1e76c1b7f"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def encode_document(model, processor, capture, doc, dest, result, args):
    if getattr(args, "visionzip_keys", False):
        raise ValueError("Encoder key-cache generation is archived; use the ordinary encoder cache")
    task = doc["task"]
    qid = str(doc["doc_id"])
    capture.reset()
    for config in (model.config, processor.config):
        config.load_audio_in_video = True
        config.num_video_frames = doc["max_num_frames"]
        config.audio_chunk_length = "max_86400"
    chat = [
        dict(
            role="user",
            content=[
                dict(type="video", video=doc["video"]),
                dict(type="text", text=doc["prompt"]),
            ],
        )
    ]
    text = processor.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    inputs = processor([text])
    with torch.inference_mode():
        embeds, _, mask = model._embed(
            inputs.input_ids.to("cuda:0"),
            getattr(inputs, "media", None),
            getattr(inputs, "media_config", None),
            None,
            None,
        )
        kinds = model._analysis_kinds
        assert bool(mask.all())
        times, scores, windows, meta = capture.pack(kinds, inputs.media)
        meta.update(
            cache_policy="common_non_visionzip_v1",
            visionzip_keys=False,
            task=task,
            doc_id=int(qid) if qid.lstrip("-").isdigit() else qid,
            max_num_frames=doc["max_num_frames"],
            audio_policy="native max_86400",
            question_prompt=doc["prompt"],
        )
        assert "audio_attn_key" not in meta and "video_attn_key" not in meta
        sample = PackedInput(
            embeds, kinds, times, scores, windows, doc["question_id"], REVISION, meta
        )
        save_packed(sample, dest)
        loaded = load_packed(dest)
        assert loaded.signature() == sample.signature(), "cache serialization changed native input"
    save(
        result,
        dict(
            state="completed",
            task=task,
            doc_id=int(qid) if qid.lstrip("-").isdigit() else qid,
            packed_path=str(dest),
            encoder_only=True,
            visionzip_keys=False,
        ),
    )
    print(task, qid, "cached", flush=True)
    del sample, loaded, embeds, mask, kinds, times, scores, windows, meta, inputs
