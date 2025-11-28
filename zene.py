import torch
from diffusers import StableDiffusionPipeline
from transformers import AutoProcessor, AutoTokenizer, AutoModelForCausalLM
from transformers import MusicgenForConditionalGeneration
import torchaudio
import os
from pydub.utils import which
import ffmpeg

print("FOUND FFMPEG:", which("ffmpeg"))
print("FOUND FFPROBE:", which("ffprobe"))

os.environ["FFMPEG_BINARY"] = r"C:\Users\User\AppData\Local\Programs\Python\Python311\ffmpeg.exe"
os.environ["FFPROBE_BINARY"] = r"C:\Users\User\AppData\Local\Programs\Python\Python311\ffprobe.exe"


# ===============================
# FFmpeg útvonal (MP3 támogatás)
# ===============================
print("=== GPU-OPTIMALIZÁLT AI ZENE GENERÁLÓ ===")
print("Detected CUDA:", torch.cuda.is_available())
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32


# ===============================
# 1. User input
# ===============================
prompt = input("Milyen zenét generáljunk? Írd le a hangulatot: ")

music_prompt = prompt
image_prompt = prompt + ", album cover, digital art, high quality"
text_prompt = f"Write a poetic short description about: {prompt}"


# ===============================
# 2. MUSICGEN (GPU)
# ===============================
print("\n[1/3] Zene generálása MusicGen GPU-val...")

# MusicGen processor és modell betöltése
processor = AutoProcessor.from_pretrained("facebook/musicgen-medium")
music_model = MusicgenForConditionalGeneration.from_pretrained(
    "facebook/musicgen-medium",
    torch_dtype=dtype
).to(device)

# Prompt előkészítése
inputs = processor(text=music_prompt, return_tensors="pt").to(device)

# Audio generálása
audio = music_model.generate(**inputs, max_new_tokens=512)
print("AUDIO STRUCTURE:", type(audio), audio)
# WAV fájl mentése
audio_tensor = audio[0].cpu().float()
torchaudio.save("final_song.wav", audio_tensor, 32000)
print(" -> WAV kész: final_song.wav")
# MP3 konverzió
(
    ffmpeg
    .input("final_song.wav")
    .output("final_song.mp3")
    .run(overwrite_output=True)
)
print(" -> MP3 kész: final_song.mp3")



# ===============================
# 3. STABLE DIFFUSION (GPU)
# ===============================
print("\n[2/3] Borítókép generálása GPU-val...")

sd = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=dtype
).to(device)

image = sd(image_prompt).images[0]
image.save("cover.png")

print(" -> Borítókép kész: cover.png")


# ===============================
# 4. LLM (Phi-2 GPU)
# ===============================
print("\n[3/3] Szöveg generálása LLM-mel (GPU)...")

phi_tok = AutoTokenizer.from_pretrained("microsoft/phi-2")

phi_model = AutoModelForCausalLM.from_pretrained(
    "microsoft/phi-2",
    torch_dtype=dtype,
    device_map="auto"
)

inputs = phi_tok(text_prompt, return_tensors="pt").to(device)

output = phi_model.generate(
    **inputs,
    max_new_tokens=150,
    do_sample=True,
    temperature=0.8,
    top_p=0.9
)

text_out = phi_tok.decode(output[0], skip_special_tokens=True)

with open("description.txt", "w", encoding="utf-8") as f:
    f.write(text_out)

print(" -> Leírás kész: description.txt")

print("\n========================================")
print("  AI Zeneprojekt teljesítve!")
print("  - final_song.mp3")
print("  - cover.png")
print("  - description.txt")
print("========================================\n")
