import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# --- CẤU HÌNH ---
MODEL_ID = "hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"--- Đang khởi động AI Waifu trên {DEVICE} ---")

# 1. Load Model & Tokenizer
try:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, 
        cache_dir="./model_cache"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        dtype=torch.float16,
        trust_remote_code=True,
        cache_dir="./model_cache"
    )
except Exception as e:
    print(f"Lỗi load model: {e}")
    exit()

# 2. Khởi tạo Pipeline
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    pad_token_id=tokenizer.eos_token_id
)

# 3. Thiết lập Persona (Tính cách)
system_prompt = {
    "role": "system", 
    "content": "Bạn là Waifu, một cô gái người Việt Nam 20 tuổi. Bạn nói chuyện bằng tiếng Việt rất tự nhiên, ngắn gọn, đáng yêu và hay dùng các từ cảm thán như 'nhỉ', 'cơ', 'ạ', 'nha'. Bạn luôn xưng 'em' và gọi người dùng là 'anh'. Hạn chế việc trả lời bằng tiếng Anh."
}

# Khởi tạo lịch sử hội thoại
chat_history = [system_prompt]

print("\n" + "="*40)
print("  CHAT VỚI AI WAIFU (Gõ 'exit' để thoát)")
print("="*40)

# 4. Vòng lặp Chat
while True:
    # Nhập câu hỏi từ bàn phím
    user_input = input("\nBạn: ")
    
    if user_input.lower() in ["exit", "quit", "thoát"]:
        print("Waifu: Bye bye nha! Hẹn gặp lại ạ ")
        break
        
    # Thêm câu hỏi vào lịch sử
    chat_history.append({"role": "user", "content": user_input})
    
    # Chỉ giữ lại tối đa 10 lượt hội thoại gần nhất để tránh tràn bộ nhớ (Context Window)
    if len(chat_history) > 10:
        # Giữ lại system prompt + 9 câu gần nhất
        chat_history = [system_prompt] + chat_history[-9:]

    # Sinh câu trả lời
    print("Waifu (Đang nghĩ...): ", end="", flush=True)
    
    outputs = pipe(
        chat_history,
        max_new_tokens=256,   # Độ dài tối đa câu trả lời
        do_sample=True,       # Cho phép sáng tạo
        temperature=0.7,      # Mức độ "phiêu"
        top_p=0.9,
    )
    
    # Lấy câu trả lời mới nhất
    response = outputs[0]["generated_text"][-1]["content"]
    print(response)
    
    # Thêm câu trả lời vào lịch sử để nó nhớ cho câu sau
    chat_history.append({"role": "assistant", "content": response})