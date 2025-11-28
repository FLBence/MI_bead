import torch
from diffusers import MusicgenForConditionalGeneration
from diffusers import StableDiffusionPipeline
from transformers import AutoTokenizer, AutoModelForCausalLM
from pydub import AudioSegment
import torchaudio

# FFmpeg útvonal

AudioSegment.converter = r"C:\ffmpeg-8.0.1-essentials_build\bin\ffmpeg.exe" 

print("=== CPU-ONLY AI ZENE GENERÁLÓ RENDSZER ===")

# 1. Felhasználói input
prompt = input("Milyen zenét generáljunk? Írd le a hangulatot: ")

music_prompt = prompt
image_prompt = prompt + ", album cover, digital art"
text_prompt = f"Write a poetic, short description about: {prompt}"

# 2. ZENE GENERÁLÁS (MusicGen CPU)
print("\n[1/3] Zene generálása CPU-n...")

device = torch.device("cpu")

music_model = MusicgenForConditionalGeneration.from_pretrained(
    "facebook/musicgen-small",
    torch_dtype=torch.float32
).to(device)

tokenizer = AutoTokenizer.from_pretrained("facebook/musicgen-small")
inputs = tokenizer(music_prompt, return_tensors="pt").to(device)

audio_values = music_model.generate(**inputs, max_new_tokens=1024)

# Mentés WAV formátumban
torchaudio.save("final_song.wav", audio_values[0].cpu(), 32000)
print("   -> WAV kész: final_song.wav")

# WAV → MP3 konverzió (FFmpeg)
wav = AudioSegment.from_wav("final_song.wav")
wav.export("final_song.mp3", format="mp3")
print("   -> MP3 kész: final_song.mp3")

# 3. BORÍTÓKÉP (Stable Diffusion CPU)
print("\n[2/3] Borítókép generálása...")

sd_pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32
).to("cpu")

image = sd_pipe(image_prompt).images[0]
image.save("cover.png")

print("   -> Borítókép elkészült: cover.png")

# 4. DALSZÖVEG/LEÍRÁS (Phi-2, CPU)

print("\n[3/3] Leírás generálása...")

phi_tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")
phi_model = AutoModelForCausalLM.from_pretrained(
    "microsoft/phi-2",
    torch_dtype=torch.float32
).to("cpu")

inputs = phi_tokenizer(text_prompt, return_tensors="pt")
output = phi_model.generate(
    **inputs,
    max_new_tokens=120,
    do_sample=True,
    temperature=0.8,
    top_p=0.9
)

text_out = phi_tokenizer.decode(output[0], skip_special_tokens=True)

with open("description.txt", "w", encoding="utf-8") as f:
    f.write(text_out)

print("   -> Leírás elkészült: description.txt")

print("\n==============================")
print(" KÉSZ!")
print(" - final_song.wav")
print(" - cover.png")
print(" - description.txt")
print("==============================")
