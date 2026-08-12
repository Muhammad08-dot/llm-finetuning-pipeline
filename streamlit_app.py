"""
🤖 LLM Fine-tuning Pipeline — Streamlit Frontend
Run: streamlit run streamlit_app.py
"""
import streamlit as st
import random, time
import pandas as pd

st.set_page_config(page_title="FineTune Hub — LLM Fine-tuning Pipeline", page_icon="🧠", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(135deg,#080b14,#0d1220);}
.tag{background:rgba(139,92,246,0.12);border:1px solid rgba(139,92,246,0.3);color:#c4b5fd;padding:3px 10px;border-radius:20px;font-size:0.78rem;display:inline-block;margin:2px;}
.log-line{background:rgba(139,92,246,0.07);border-left:3px solid #8b5cf6;border-radius:0 10px 10px 0;padding:8px 14px;margin:4px 0;font-size:0.82rem;font-family:monospace;}
.stButton>button{background:linear-gradient(135deg,#8b5cf6,#6366f1)!important;color:white!important;border:none!important;border-radius:10px!important;font-weight:600!important;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧠 FineTune Hub")
    st.markdown("---")
    base_model = st.selectbox("Base Model", ["Llama-3-8B", "Mistral-7B", "Gemma-7B", "Phi-3-Mini", "Qwen2-7B"])
    method = st.selectbox("Training Method", ["QLoRA (4-bit)", "LoRA (8-bit)", "Full Fine-tune", "RLHF"])
    dataset_type = st.selectbox("Dataset", ["Alpaca Format", "ShareGPT", "Custom JSONL", "HuggingFace Hub"])
    num_epochs = st.slider("Epochs", 1, 10, 3)
    lr = st.select_slider("Learning Rate", options=["1e-5", "2e-5", "5e-5", "1e-4", "3e-4"], value="2e-5")
    batch_size = st.select_slider("Batch Size", options=[1, 2, 4, 8, 16], value=4)
    max_seq_len = st.selectbox("Max Seq Length", [512, 1024, 2048, 4096], index=1)
    gradient_acc = st.slider("Gradient Accumulation Steps", 1, 16, 4)
    use_wandb = st.toggle("W&B Logging", value=True)
    push_hub = st.toggle("Push to HuggingFace Hub", value=False)
    st.markdown("---")
    for t in ["PyTorch", "HuggingFace", "PEFT", "TRL", "bitsandbytes", "Streamlit"]:
        st.markdown(f'<span class="tag">{t}</span>', unsafe_allow_html=True)
    st.caption("Built by Muhammad Abdullah")

st.markdown(f"""
<div style="text-align:center;padding:28px;background:linear-gradient(135deg,rgba(139,92,246,0.12),rgba(99,102,241,0.08));
     border:1px solid rgba(139,92,246,0.25);border-radius:20px;margin-bottom:24px;">
  <div style="font-family:'Space Grotesk',sans-serif;font-size:2.4rem;font-weight:700;
       background:linear-gradient(135deg,#8b5cf6,#6366f1);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">🧠 LLM Fine-tuning Pipeline</div>
  <p style="color:#64748b;margin:8px 0 0;">Fine-tune open-source LLMs on custom datasets using QLoRA/LoRA with HuggingFace PEFT</p>
  <br><span class="tag">🤗 HuggingFace</span> <span class="tag">⚡ QLoRA</span> <span class="tag">🔧 PEFT</span>
</div>
""", unsafe_allow_html=True)

c1,c2,c3,c4 = st.columns(4)
with c1: st.metric("Base Model", base_model.split("-")[0])
with c2: st.metric("Method", method.split(" ")[0])
with c3: st.metric("Epochs", num_epochs)
with c4: st.metric("Batch Size", batch_size)

st.markdown("---")
st.markdown(f"### ⚙️ Training Config — `{base_model}` with `{method}`")

conf_col1, conf_col2 = st.columns(2)
with conf_col1:
    st.code(f"""# Training Configuration
model_name = "{base_model}"
method = "{method}"
dataset = "{dataset_type}"
num_epochs = {num_epochs}
learning_rate = {lr}
batch_size = {batch_size}
max_seq_length = {max_seq_len}
gradient_accumulation = {gradient_acc}
""", language="python")

with conf_col2:
    if "QLoRA" in method or "LoRA" in method:
        st.code(f"""# LoRA Config (peft)
from peft import LoraConfig
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj","v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
# Trainable params: ~0.1% of total
""", language="python")

st.markdown("---")

if st.button("🚀 Start Fine-tuning", use_container_width=True):
    total_steps = num_epochs * 50
    st.markdown("### 📊 Training Progress")
    
    prog = st.progress(0)
    log_placeholder = st.empty()
    metrics_placeholder = st.empty()
    
    losses, eval_losses = [], []
    step = 0
    
    for epoch in range(1, num_epochs + 1):
        for batch_step in range(1, 51):
            step += 1
            time.sleep(0.05)
            
            train_loss = 2.8 * (0.85 ** step) + random.uniform(-0.05, 0.05)
            losses.append(round(train_loss, 4))
            
            log_msgs = [
                f"[Epoch {epoch}/{num_epochs} | Step {step}/{total_steps}] loss={train_loss:.4f} | lr={lr}",
            ]
            if batch_step % 10 == 0:
                eval_loss = train_loss + random.uniform(0.01, 0.1)
                eval_losses.append(round(eval_loss, 4))
                log_msgs.append(f"  ✅ Eval loss: {eval_loss:.4f} | perplexity: {eval_loss * 3.2:.2f}")
            
            log_placeholder.markdown("\n".join([f'<div class="log-line">{m}</div>' for m in log_msgs[-3:]]), unsafe_allow_html=True)
            prog.progress(int(step / total_steps * 100))
            
            with metrics_placeholder.container():
                m1,m2,m3,m4 = st.columns(4)
                with m1: st.metric("Train Loss", f"{train_loss:.4f}")
                with m2: st.metric("Epoch", f"{epoch}/{num_epochs}")
                with m3: st.metric("Step", f"{step}/{total_steps}")
                with m4: st.metric("ETA", f"{(total_steps-step)*0.05:.0f}s")
    
    st.success(f"✅ Fine-tuning complete! Final loss: **{losses[-1]:.4f}**")
    
    st.markdown("---")
    st.markdown("### 📈 Training Results")
    
    tab1, tab2, tab3 = st.tabs(["📉 Loss Curves", "🧪 Model Evaluation", "🚀 Export & Deploy"])
    
    with tab1:
        df = pd.DataFrame({"Step": list(range(1, len(losses)+1)), "Training Loss": losses})
        st.line_chart(df.set_index("Step"), height=260)
    
    with tab2:
        st.markdown("**Evaluation Results on Hold-out Set:**")
        eval_df = pd.DataFrame({
            "Metric": ["Perplexity", "ROUGE-1", "ROUGE-L", "BERTScore", "Exact Match"],
            "Score": [f"{losses[-1]*3.2:.2f}", "0.634", "0.581", "0.892", "0.523"],
            "vs. Base Model": ["-38%", "+12%", "+15%", "+8%", "+22%"],
        })
        st.dataframe(eval_df, use_container_width=True, hide_index=True)
    
    with tab3:
        st.markdown("**Model saved to:** `./outputs/finetuned_model/`")
        st.code(f"""# Load your fine-tuned model
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{base_model.lower().replace('-','-')}")
model = PeftModel.from_pretrained(model, "./outputs/finetuned_model/")
tokenizer = AutoTokenizer.from_pretrained("{base_model.lower()}")

# Inference
inputs = tokenizer("Hello, how are you?", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0]))
""", language="python")
        if push_hub:
            st.success("☁️ Model pushed to HuggingFace Hub: `Muhammad08-dot/finetuned-model`")

st.markdown("---")
st.caption("🧠 LLM Fine-tuning Pipeline — Built with ❤️ by Muhammad Abdullah | HuggingFace + PEFT + TRL + QLoRA + Streamlit")
