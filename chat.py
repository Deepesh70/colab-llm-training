import torch
import tiktoken
from gpt import GPTModel

def format_prompt(instruction):
    return f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n"

def generate_chat(model, tokenizer, prompt, max_new_tokens, context_size, temperature=0.8, top_k=40):
    formatted_prompt = format_prompt(prompt)
    idx = torch.tensor(tokenizer.encode(formatted_prompt)).unsqueeze(0).to(model.out_head.weight.device)
    stop_token = 50256 

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        
        with torch.no_grad():
            logits = model(idx_cond)
        
        logits = logits[:, -1, :] 
        
        if temperature > 0.0:
            logits = logits / temperature
            
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
            
        probs = torch.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        
        if idx_next.item() == stop_token:
            break
            
        idx = torch.cat((idx, idx_next), dim=1)
        
    response_tokens = idx[0].tolist()[len(tokenizer.encode(formatted_prompt)):]
    return tokenizer.decode(response_tokens)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Initializing Cloud Inference Engine...")
    
    model = GPTModel(
        vocab_size=50257, embedding_dim=768, context_length=1024, 
        drop_rate=0.0, num_heads=12, num_layers=12, qkv_bias=True
    )
    
    # CRITICAL: Loading the weights directly from your Google Drive
    DRIVE_PATH = "/content/drive/MyDrive/gpt2_chatbot_sft.pth"
    print(f"Loading weights from {DRIVE_PATH}...")
    
    try:
        model.load_state_dict(torch.load(DRIVE_PATH, map_location=device, weights_only=True))
    except FileNotFoundError:
        print("ERROR: Could not find weights in Drive. Did training finish?")
        exit()
        
    model.to(device)
    model.eval() 
    
    tokenizer = tiktoken.get_encoding("gpt2")
    
    print("\n--- Chatbot Ready ---")
    while True:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit"]:
            break
            
        response = generate_chat(
            model=model, tokenizer=tokenizer, prompt=user_input, 
            max_new_tokens=200, context_size=1024, temperature=0.7, top_k=40
        )
        print(f"Bot: {response}\n")