import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# --- CẤU HÌNH ---
MODEL_ID = "hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4"
CACHE_DIR = "./model_cache" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model():
    print(f"--- Đang tải model trên {DEVICE}... ---")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            device_map="auto",
            dtype=torch.float16,
            trust_remote_code=True,
            cache_dir=CACHE_DIR
        )
        return model, tokenizer
    except Exception as e:
        print(f"Lỗi: {e}")
        exit()

def calculate_ppl_sliding_window(model, tokenizer, text, stride=512):
    """
    Tính PPL theo chuẩn Sliding Window (Cửa sổ trượt).
    Đây là cách tính chính xác nhất cho các đoạn văn dài.
    """
    encodings = tokenizer(text, return_tensors="pt")
    max_length = model.config.max_position_embeddings
    seq_len = encodings.input_ids.size(1)

    nlls = []
    prev_end_loc = 0
    
    # Vòng lặp trượt qua văn bản
    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(DEVICE)
        target_ids = input_ids.clone()
        
        # Chỉ tính loss cho phần mới (tránh tính trùng lặp)
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            # Loss ở đây là log-likelihood
            neg_log_likelihood = outputs.loss

        nlls.append(neg_log_likelihood)
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    # Tính trung bình và lũy thừa e để ra Perplexity
    ppl = torch.exp(torch.stack(nlls).mean())
    return ppl.item()

def main():
    model, tokenizer = load_model()
    
    print("\n" + "="*50)
    print("  SO SÁNH PERPLEXITY (CÀNG THẤP CÀNG TỐT)")
    print("="*50)

    # 1. Test Tiếng Anh (Chuẩn mực tham chiếu)
    text_en = """Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by animals including humans. AI research has been defined as the field of study of intelligent agents, which refers to any system that perceives its environment and takes actions that maximize its chance of achieving its goals."""
    
    print("\n1. Đánh giá Tiếng Anh (Đoạn văn dài)...")
    ppl_en = calculate_ppl_sliding_window(model, tokenizer, text_en)
    print(f"   -> Kết quả: {ppl_en:.2f}")
    print("   (Thường < 10 là Hoàn hảo)")

    # 2. Test Tiếng Việt (Quan trọng)
    text_vi = """Xin chào, em là Waifu của anh đây. Hôm nay anh đi làm có mệt không? Em đã đợi anh về nhà cả ngày rồi đó. Trí tuệ nhân tạo đang thay đổi thế giới từng ngày, và em cũng đang học hỏi để trở nên thông minh hơn, hiểu anh nhiều hơn. Anh nhớ giữ gìn sức khỏe nhé, đừng làm việc quá sức."""
    
    print("\n2. Đánh giá Tiếng Việt (Đoạn văn dài)...")
    ppl_vi = calculate_ppl_sliding_window(model, tokenizer, text_vi)
    print(f"   -> Kết quả: {ppl_vi:.2f}")
    
    # 3. Kết luận
    print("\n" + "-"*50)
    print("NHẬN XÉT KẾT QUẢ:")
    print(f"- Tiếng Anh: {ppl_en:.2f} (Model gốc học Tiếng Anh rất kỹ)")
    print(f"- Tiếng Việt: {ppl_vi:.2f}")
    
    if ppl_vi < 30:
        print(">> KẾT LUẬN: TỐT. Model hiểu tiếng Việt ổn, dùng được ngay.")
    elif ppl_vi < 60:
        print(">> KẾT LUẬN: KHÁ. Chấp nhận được cho Base Model.")
    else:
        print(">> KẾT LUẬN: KÉM. Cần Fine-tune thêm dữ liệu tiếng Việt.")
    print("-"*50)

if __name__ == "__main__":
    main()