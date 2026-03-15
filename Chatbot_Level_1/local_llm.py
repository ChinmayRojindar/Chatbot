import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_NAME="microsoft/Phi-3-mini-4k-instruct"

print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0))

quant_config=BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)
model=AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quant_config,
    device_map="auto",
)

def generate_reply(chat_history,user_message,max_new_tokens=128):
    """
    chat_history: list[(user,assistant)]
    user_message: str
    """
    # Build a simple chat-style prompt
    system = "You are a helpful assistant.\n"
    conv = ""
    for u,a in chat_history:
        conv += f"User : {u}\n Assistant: {a}\n "

    conv+=f"User:{user_message}\n Assistant:"

    inputs = tokenizer(conv, return_tensors="pt").to("cuda")

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
        )
    text=tokenizer.decode(out[0],skip_special_tokens=True)

    #extract just the last asistant answer
    if "Assistant:" in text:
        text=text.split("Assistant:")[-1].strip()

    return text




