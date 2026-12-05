"""CogStream's Stage 1 text selector for reference-history evaluation."""

from .types import RetrievalHit


class HDRRetriever:
    def __init__(self, select_qas, parse_qa_selection, model, tokenizer):
        self.select_qas = select_qas
        self.parse_qa_selection = parse_qa_selection
        self.model = model
        self.tokenizer = tokenizer

    def retrieve(self, query, history, top_k):
        if not history or not top_k:
            return []
        selection = self.select_qas(
            query.question,
            [turn.question for turn in history],
            [turn.answer for turn in history],
            self.model,
            self.tokenizer,
        )
        positions, _ = self.parse_qa_selection(selection, len(history))
        return [RetrievalHit(history[position].turn_id) for position in positions[:top_k]]


def load_hdr_retriever(model_path, adapter_path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from model.cogreasoner_chat import parse_qa_selection
    from model.qaselect_module_predict import select_qas

    if not torch.cuda.is_available():
        raise ValueError("The text-only HDR benchmark requires a CUDA GPU.")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(model, adapter_path, adapter_name="language_module")
    model.set_adapter("language_module")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return HDRRetriever(select_qas, parse_qa_selection, model.to("cuda").eval(), tokenizer)
