import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import evaluate
import json

# --- CẤU HÌNH ---
MODEL_ID = "hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
REPORT_FILE = "bao_cao_full_metrics.txt"

# --- DỮ LIỆU TEST (Giả lập tập Validation) ---
# Format: {"input": "Câu hỏi người dùng", "reference": "Câu trả lời mẫu mong muốn"}
dataset = [
    {
        "input": "Xin chào, bạn tên là gì?",
        "reference": "Em tên là Waifu, trợ lý ảo của anh ạ."
    },
    {
        "input": "Waifu là gì thế?",
        "reference": "Waifu là từ dùng để chỉ một nhân vật nữ ảo mà ai đó rất yêu thích."
    },
    {
        "input": "Hôm nay trời đẹp nhỉ?",
        "reference": "Vâng, trời hôm nay rất đẹp, rất thích hợp để đi chơi đó anh."
    },
    {
        "input": "Bạn có biết hát không?",
        "reference": "Em chưa biết hát, nhưng em có thể trò chuyện với anh cả ngày."
    }
]

def main():
    print(f"--- Đang tải model trên {DEVICE}... ---")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            device_map="auto",
            dtype=torch.float16,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"Lỗi load model: {e}")
        return

    # Load metrics từ thư viện evaluate
    print("Đang tải các công cụ đánh giá (BLEU, ROUGE)...")
    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")

    predictions = []
    references = []

    print("\n--- BẮT ĐẦU CHẤM ĐIỂM ---")
    for item in dataset:
        # 1. Tạo Prompt (System + User)
        messages = [
            {"role": "system", "content": "Bạn là Waifu, trả lời ngắn gọn, tình cảm bằng tiếng Việt."},
            {"role": "user", "content": item["input"]}
        ]
        
        # 2. Convert sang format của Llama 3
        input_ids = tokenizer.apply_chat_template(
            messages, 
            add_generation_prompt=True, 
            return_tensors="pt"
        ).to(DEVICE)

        # 3. AI sinh câu trả lời
        outputs = model.generate(
            input_ids,
            max_new_tokens=100,
            do_sample=False, # Tắt ngẫu nhiên để kết quả nhất quán khi test
            pad_token_id=tokenizer.eos_token_id
        )
        
        # Cắt bỏ phần prompt, chỉ lấy phần AI trả lời mới
        response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)
        
        print(f"User: {item['input']}")
        print(f"Ref : {item['reference']}")
        print(f"AI  : {response}")
        print("-" * 30)

        predictions.append(response)
        references.append(item["reference"])

    # --- TÍNH TOÁN METRICS ---
    print("\nĐang tính toán số liệu...")
    
    # Tính BLEU
    # BLEU cần reference dạng list of list [[ref1], [ref2]]
    bleu_score = bleu.compute(predictions=predictions, references=[[r] for r in references])
    
    # Tính ROUGE
    rouge_score = rouge.compute(predictions=predictions, references=references)

    # --- XUẤT BÁO CÁO ---
    print(f"\n>> KẾT QUẢ ĐÁNH GIÁ ĐÃ LƯU VÀO {REPORT_FILE}")
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("BÁO CÁO ĐÁNH GIÁ METRICS (BLEU/ROUGE)\n")
        f.write("=======================================\n")
        f.write(f"Model: {MODEL_ID}\n\n")
        
        f.write("1. BLEU SCORE:\n")
        f.write(f"   BLEU: {bleu_score['bleu']:.4f}\n")
        f.write("   (Lưu ý: Với chatbot, BLEU thấp (< 0.3) là bình thường vì AI sáng tạo từ ngữ khác văn mẫu)\n\n")
        
        f.write("2. ROUGE SCORE:\n")
        f.write(f"   ROUGE-1: {rouge_score['rouge1']:.4f}\n")
        f.write(f"   ROUGE-2: {rouge_score['rouge2']:.4f}\n")
        f.write(f"   ROUGE-L: {rouge_score['rougeL']:.4f}\n\n")
        
        f.write("3. CHI TIẾT CÁC CÂU:\n")
        for i, (pred, ref) in enumerate(zip(predictions, references)):
            f.write(f"Câu {i+1}:\n")
            f.write(f" - Mẫu: {ref}\n")
            f.write(f" - AI : {pred}\n")
            f.write("-" * 20 + "\n")

if __name__ == "__main__":
    main()