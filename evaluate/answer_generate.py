import torch
import json
import os
import re
from torch.distributed import init_process_group
import random
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor
from peft import PeftModel
import argparse
from contextlib import nullcontext
from functools import partial
from typing import Callable
from zlib import crc32

if __package__:
    from .qa_retrieval.cogstream import BGEEncoder, RETRIEVERS, make_retriever
    from .qa_retrieval.dataset import align_segments, dialogue_paths, load_dialogue
    from .qa_retrieval.types import QARetriever
else:
    from qa_retrieval.cogstream import BGEEncoder, RETRIEVERS, make_retriever
    from qa_retrieval.dataset import align_segments, dialogue_paths, load_dialogue
    from qa_retrieval.types import QARetriever


def natural_sort_segments(folder_path):
    file_list = os.listdir(folder_path)

    pattern = re.compile(r"segment_(\d+)")

    def extract_number(filename):
        match = pattern.search(filename)
        if match:
            return int(match.group(1))
        else:
            return 999999

    sorted_files = sorted(file_list, key=extract_number)
    return sorted_files

def save_to_json(video_name, data, folder_path):
    os.makedirs(folder_path, exist_ok=True)
    file_path = os.path.join(folder_path, f"{video_name}.json")
    data_dict = {"video_name": video_name, "Data": data}
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data_dict, f, ensure_ascii=False, indent=4)

def get_selection_output(selection):
    if_visual = True
    selected_indices = []
    cleaned_str = selection.strip('[]')
    parts = cleaned_str.split(',')
    if parts and parts[0]:
        first_char = parts[0].strip()
        if first_char == 'no':
            if_visual = False
            parts = parts[1:]
        elif first_char == 'yes':
            if_visual = True
            parts = parts[1:]

    for part in parts:
        stripped_part = part.strip()
        if stripped_part:
            try:
                selected_indices.append(int(stripped_part))
            except ValueError:
                continue
    return selected_indices, if_visual

@torch.inference_mode()
def infer(
    conversation, model, processor, *, select=None, hdr_top_k=None, answer_adapter=True,
    generation_seed=None,
):
    inputs = processor(
        conversation=conversation,
        add_system_prompt=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )
    inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.bfloat16) # Match compute dtype
    if select is None:
        model.set_adapter("language_module")
        selection_options = {"select_top_k": hdr_top_k} if hdr_top_k is not None else {}
        inputs = model.qa_selection(**inputs, mode="FCC", **selection_options)
    else:
        inputs = model.qa_selection(**inputs, mode="gt", select_gt=select, if_visual=True)

    active_adapter = nullcontext()
    if answer_adapter:
        model.set_adapter("full_module")
    elif select is None:
        active_adapter = model.disable_adapter()

    controlled = select is not None or hdr_top_k is not None
    generation_options = {"do_sample": False, "num_beams": 1} if controlled else {}
    if generation_seed is not None:
        # Visual clustering also uses randomness. Match the seeds across retrievers and ranks.
        random.seed(generation_seed)
        torch.manual_seed(generation_seed)
    with active_adapter:
        output_ids, selection_module_output = model.generate(
            **inputs, max_new_tokens=1024, **generation_options
        )
    response = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    return response, selection_module_output

class VideoDataset(Dataset):
    def __init__(self, video_dir, query_dir):
        self.video_and_querychain = []
        all_files = os.listdir(query_dir)
        for json_file in all_files:
            if json_file.endswith(".json"):
                video_name = json_file.replace(".json", "")
                video_path = os.path.join(video_dir, video_name)
                if os.path.exists(video_path):
                    with open(os.path.join(query_dir, json_file), 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    self.video_and_querychain.append({"video_path":video_path, "query_chains":data})
                else:
                    print(f"Warning: video file {video_path} not found, corresponding JSON file is {json_file}")
        print(f"Total {len(self.video_and_querychain)} samples.")

    def __len__(self):
        return len(self.video_and_querychain)

    def __getitem__(self, idx):
        video_path = self.video_and_querychain[idx]["video_path"]
        query_chain = self.video_and_querychain[idx]["query_chains"][0]
        return {"video_path": video_path, "query_chain": query_chain}

def inference(model, dataloader, processor, save_dir):
    with tqdm(total=len(dataloader), desc=f"now generate") as pbar:
        for video_id, batch in enumerate(dataloader):
            data = []
            video_answer = []
            video_path = batch["video_path"][0]
            query_chain = batch["query_chain"]
            conversation = [{"role": "system", "content": "You are a helpful assistant."}]

            segments = {}
            for qa in query_chain:
                t = qa["info"]["Event_Time"].item()
                if t not in segments:
                    segments[t] = []
                segments[t].append(qa)

            sorted_times = sorted(segments.keys())
            hist_num = 0
            for current_query_time, file_name in zip(sorted_times, natural_sort_segments(video_path)):
                querys = [qa["Q"][0] for qa in segments[current_query_time]]
                full_path = os.path.join(video_path, file_name)
                cov = {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": {"video_path": full_path, "fps": 1, "max_frames": 180}},
                        {"type": "text", "text": querys[0]}
                        ]
                }
                for i, qa in enumerate(segments[current_query_time]):
                    if i == 0:
                        conversation.append(cov)
                    else:
                        conversation.append({"role": "user", "content": qa["Q"][0]})
                    output, selection = infer(conversation, model, processor)
                    if_visual = True
                    if hist_num > 0:
                        indices, if_visual = get_selection_output(selection)
                        relevance = [1 if i in indices else 0 for i in range(hist_num)]
                    else:
                        relevance = []
                        if_visual = True
                    video_answer.append({"qa_id":hist_num, "question":qa["Q"][0], "answer":qa["A"][0], "prediction":output, "predicted_coi":relevance, "predicted_visual":if_visual, "coi":qa["info"]["relevance"][0]})
                    hist_num += 1
                    conversation.append({
                        "role": "assistant",
                        "content": output,
                    })
            data.append(video_answer) 
            save_to_json(os.path.basename(video_path), data, save_dir)
            pbar.update(1)


def controlled_inference(
    model, playback, processor, save_dir, retriever_name, top_k, answer_adapter,
    new_retriever: Callable[[], QARetriever] | None,
):
    for video_id, segments in tqdm(playback, desc="now generate"):
        retriever = new_retriever() if new_retriever is not None else None
        history = []
        conversation = [{"role": "system", "content": "You are a helpful assistant."}]
        predictions = []

        for clip, turns in segments:
            for index, turn in enumerate(turns):
                query = turn.query
                content = query.question
                if index == 0:
                    content = [
                        {"type": "video", "video": {"video_path": str(clip), "fps": 1, "max_frames": 180}},
                        {"type": "text", "text": query.question},
                    ]
                conversation.append({"role": "user", "content": content})

                hits = None if retriever is None else retriever.retrieve(query, history, top_k)
                selected_for_prompt = None if hits is None else [hit.turn_id for hit in hits]
                output, selection = infer(
                    conversation, model, processor, select=selected_for_prompt,
                    hdr_top_k=top_k if retriever is None else None,
                    answer_adapter=answer_adapter, generation_seed=crc32(video_id.encode(), query.turn_id),
                )
                selected_ids, if_visual = get_selection_output(selection)
                scores = {hit.turn_id: hit.score for hit in hits or ()}
                included = set(selected_ids)
                predictions.append({
                    "qa_id": query.turn_id,
                    "question": query.question,
                    "answer": turn.reference_answer,
                    "prediction": output,
                    "predicted_coi": [int(previous.turn_id in included) for previous in history],
                    "predicted_visual": if_visual,
                    "coi": json.dumps(turn.relevance),
                    "qa_retrieval": {
                        "method": retriever_name,
                        "visual_policy": "always",
                        "top_k": top_k,
                        "selected_count": len(included),
                        "ranked_hits": [
                            {"turn_id": turn_id, "score": scores.get(turn_id)}
                            for turn_id in selected_ids
                        ],
                    },
                })
                history.append(turn.to_history(output))
                conversation.append({"role": "assistant", "content": output})

        save_to_json(video_id, [predictions], save_dir)


def setup(rank, local_rank, world_size):
    torch.cuda.set_device(local_rank)
    init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.manual_seed(42 + rank)
    random.seed(42 + rank)


def parse_args():
    parser = argparse.ArgumentParser(description="Run VideoLLaMA3 inference with custom paths.")
    parser.add_argument("--model_path", type=str, default="model", help="Path to the base model directory.")
    parser.add_argument("--lora_adapter_1_path", help="Path to the answer-generation (Stage 2) LoRA.")
    parser.add_argument("--lora_adapter_2_path", help="Path to the HDR (Stage 1) LoRA.")
    parser.add_argument("--video_dir", required=True, help="Directory containing test video files.")
    parser.add_argument("--query_dir", required=True, help="Directory containing test query (QA) files.")
    parser.add_argument("--save_dir", type=str, default="evaluate/results", help="Directory to save the result.")
    parser.add_argument("--qa-retriever", choices=("hdr", *RETRIEVERS), default="hdr")
    parser.add_argument("--qa-visual-policy", choices=("native", "always"))
    parser.add_argument("--qa-top-k", type=int, help="Maximum historical turns for a controlled run (default: 5).")
    parser.add_argument(
        "--qa-embedding-device", choices=("cpu", "cuda"), default="cpu",
        help="Device for the dense text encoder (default: cpu).",
    )
    parser.add_argument("--video-id", action="append", help="Restrict a controlled run to this video ID. Repeat as needed.")
    args = parser.parse_args()
    if args.qa_visual_policy is None:
        args.qa_visual_policy = "native" if args.qa_retriever == "hdr" else "always"
    if args.qa_retriever != "hdr" and args.qa_visual_policy != "always":
        parser.error(f"{args.qa_retriever} retrieval requires --qa-visual-policy always")
    if args.qa_retriever == "hdr" and not args.lora_adapter_2_path:
        parser.error("HDR requires --lora_adapter_2_path (the Stage 1 adapter)")
    if args.qa_visual_policy == "native":
        if not args.lora_adapter_1_path:
            parser.error("native HDR requires --lora_adapter_1_path (the Stage 2 adapter)")
        if args.qa_top_k is not None or args.video_id:
            parser.error("--qa-top-k and --video-id require --qa-visual-policy always")
    elif args.qa_top_k is None:
        args.qa_top_k = 5
    elif args.qa_top_k < 1:
        parser.error("--qa-top-k must be positive")
    return args


def load_answer_model(args, device):
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if args.lora_adapter_1_path:
        model = PeftModel.from_pretrained(model, args.lora_adapter_1_path, adapter_name="full_module")
    if args.qa_retriever == "hdr":
        if args.lora_adapter_1_path:
            model.load_adapter(args.lora_adapter_2_path, adapter_name="language_module")
        else:
            model = PeftModel.from_pretrained(model, args.lora_adapter_2_path, adapter_name="language_module")
    return model.to(device).eval()


def main():
    args = parse_args()
    global_rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    controlled = args.qa_visual_policy == "always"

    if controlled:
        playback = []
        for path in dialogue_paths(args.query_dir, args.video_id):
            dialogue = load_dialogue(path)
            playback.append((dialogue.video_id, align_segments(dialogue, args.video_dir)))
        # Each video belongs to exactly one rank, including when the count is uneven.
        playback = playback[global_rank::world_size]
        if not playback:
            return

    if controlled:
        # Controlled workers evaluate independently and never perform collectives.
        torch.cuda.set_device(local_rank)
        torch.manual_seed(42 + global_rank)
        random.seed(42 + global_rank)
    else:
        setup(global_rank, local_rank, world_size)
    answer_device = torch.device("cuda", local_rank)
    model = load_answer_model(args, answer_device)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    if controlled:
        new_retriever = None
        if args.qa_retriever != "hdr":
            embedding_device = answer_device if args.qa_embedding_device == "cuda" else "cpu"
            encoder = BGEEncoder(embedding_device)
            new_retriever = partial(make_retriever, args.qa_retriever, encoder)
        controlled_inference(
            model, playback, processor, args.save_dir, args.qa_retriever, args.qa_top_k,
            bool(args.lora_adapter_1_path), new_retriever,
        )
    else:
        dataset = VideoDataset(args.video_dir, args.query_dir)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=global_rank)
        dataloader = DataLoader(dataset, batch_size=1, sampler=sampler)
        inference(model=model, dataloader=dataloader, processor=processor, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
