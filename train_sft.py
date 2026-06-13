import torch
import torch.nn as nn
from gpt import GPTModel
from instruction_dataset import create_sft_dataloader

def main():
    VOCAB_SIZE = 50257
    EMBEDDING_DIM = 768
    CONTEXT_LENGTH = 1024
    NUM_HEADS = 12
    NUM_LAYERS = 12
    
    BATCH_SIZE = 4
    EPOCHS = 1
    LEARNING_RATE = 5e-5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Cloud SFT on device: {device}")

    # Pointing to the dataset you will download directly to the Colab container
    train_loader = create_sft_dataloader("alpaca_data.json", batch_size=BATCH_SIZE, max_length=CONTEXT_LENGTH)

    model = GPTModel(
        vocab_size=VOCAB_SIZE, embedding_dim=EMBEDDING_DIM, context_length=CONTEXT_LENGTH,
        drop_rate=0.0, num_heads=NUM_HEADS, num_layers=NUM_LAYERS, qkv_bias=True
    )
    
    print("Loading pre-trained GPT-2 checkpoint...")
    # This assumes load_weights.py was already run in Colab and generated this file locally
    model.load_state_dict(torch.load("gpt2_124m_custom.pth", map_location=device, weights_only=True))
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=50256)
    scaler = torch.amp.GradScaler('cuda')

    print("Beginning Supervised Fine-Tuning with Mixed Precision (float16)...")
    
    try:
        for epoch in range(EPOCHS):
            model.train()
            total_loss = 0.0
            
            for batch_idx, (input_batch, target_batch) in enumerate(train_loader):
                input_batch = input_batch.to(device)
                target_batch = target_batch.to(device)

                optimizer.zero_grad()
                
                # CRITICAL T4 CHANGE: float16, not bfloat16
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    logits = model(input_batch)
                    loss = criterion(logits.view(-1, logits.size(-1)), target_batch.view(-1))
                
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                
                total_loss += loss.item()
                
                if batch_idx % 100 == 0:
                    print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
                
                # Cloud periodic save - writing directly to Google Drive
                if batch_idx % 1000 == 0 and batch_idx > 0:
                    drive_path = f"/content/drive/MyDrive/gpt2_checkpoint_batch_{batch_idx}.pth"
                    torch.save(model.state_dict(), drive_path)
                    print(f"\n[Auto-Save] Checkpoint pushed to Drive at batch {batch_idx}")

            avg_loss = total_loss / len(train_loader)
            print(f"Epoch [{epoch+1}/{EPOCHS}] | Average SFT Loss: {avg_loss:.4f}")

        # Final save to Google Drive
        torch.save(model.state_dict(), "/content/drive/MyDrive/gpt2_chatbot_sft.pth")
        print("SFT complete successfully. Final chatbot weights saved to Google Drive.")

    except KeyboardInterrupt:
        print("\n" + "="*50)
        print("TRAINING INTERRUPTED. Executing emergency save to Drive...")
        torch.save(model.state_dict(), "/content/drive/MyDrive/gpt2_chatbot_interrupted.pth")
        print("Emergency checkpoint safely written to Google Drive.")
        print("="*50)

if __name__ == "__main__":
    main()