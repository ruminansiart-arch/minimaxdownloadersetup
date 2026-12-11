import os
import subprocess
import sys

# --- Configuration ---
COMFYUI_DIR = "/workspace/ComfyUI"
CUSTOM_NODES_DIR = os.path.join(COMFYUI_DIR, "custom_nodes")
MODELS_DIR = os.path.join(COMFYUI_DIR, "models")

# Ensure directories exist
os.makedirs(CUSTOM_NODES_DIR, exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "unet"), exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "clip"), exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "vae"), exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "loras"), exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "checkpoints"), exist_ok=True)

def run_command(cmd):
    print(f"Running: {' '.join(cmd)}")
    subprocess.check_call(cmd)

def download_file(url, dest_path):
    if os.path.exists(dest_path):
        print(f"File already exists: {dest_path}")
        return
    
    print(f"Downloading {url} to {dest_path}...")
    # Using -c for resume capability
    run_command(["wget", "-c", url, "-O", dest_path])

# --- 1. Install Custom Nodes ---
def install_custom_nodes():
    nodes = [
        ("https://github.com/kijai/ComfyUI-KJNodes", "ComfyUI-KJNodes"),
        ("https://github.com/yolain/ComfyUI-Easy-Use", "ComfyUI-Easy-Use"),
        ("https://github.com/Suzie1/ComfyUI_Comfyroll_CustomNodes", "ComfyUI_Comfyroll_CustomNodes"),
        ("https://github.com/jamesWalker55/comfyui-various", "comfyui-various"),
        ("https://github.com/M1kep/ComfyLiterals", "ComfyLiterals"),
        ("https://github.com/T8mars/comfyui-minimax-h3-audio-T8", "comfyui-minimax-h3-audio-T8"),
        ("https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite", "ComfyUI-VideoHelperSuite"),
        ("https://github.com/mo-akkakk/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles", "ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles"),
        # KayTool
        ("https://github.com/kk8bit/KayTool", "kaytool"),
    ]

    for repo_url, folder_name in nodes:
        node_folder = os.path.join(CUSTOM_NODES_DIR, folder_name)
        
        if not os.path.exists(node_folder):
            print(f"Cloning {folder_name}...")
            run_command(["git", "clone", repo_url, node_folder])
        else:
            print(f"{folder_name} already exists.")
            # Special case for KayTool: pull latest updates if it already exists
            if folder_name == "kaytool":
                print(f"Updating {folder_name} to the latest version...")
                try:
                    run_command(["git", "-C", node_folder, "pull"])
                except subprocess.CalledProcessError:
                    print(f"⚠️ Warning: Could not update {folder_name}. You may need to pull it manually.")
            
        req_file = os.path.join(node_folder, "requirements.txt")
        if os.path.exists(req_file):
            print(f"Installing requirements for {folder_name}...")
            run_command([sys.executable, "-m", "pip", "install", "-r", req_file])

# --- 2. Download Models ---
def download_models():
    # ==========================================
    # INITIALIZE XET / HF_TRANSFER & TOKEN
    # ==========================================
    print("Setting up Hugging Face Xet (hf_transfer) for faster downloads...")
    
    # Install/upgrade necessary libraries
    run_command([sys.executable, "-m", "pip", "install", "-U", "huggingface_hub[hf_transfer]", "hf_xet"])
    
    # Enable the Rust-based high-performance transfer engine
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["HF_HUB_ENABLE_HF_XET"] = "1"
    
    # --- HARDCODED TOKEN ---
    os.environ["HF_TOKEN"] = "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"
    
    # Import after setting env vars to ensure it applies
    from huggingface_hub import hf_hub_download
    print("Xet/HF_Transfer initialized successfully.\n")

    # --- 1. UNET ---
    unet_repo = "smhfacct/Minimax-H3-fl2va-ref2va-hybrid-models"
    unet_filename = "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"
    unet_path = os.path.join(MODELS_DIR, "unet", unet_filename)
    if not os.path.exists(unet_path):
        print(f"Downloading {unet_filename} via Xet...")
        hf_hub_download(repo_id=unet_repo, filename=unet_filename, local_dir=os.path.join(MODELS_DIR, "unet"))

    # --- 2. Turbo LoRA ---
    lora_turbo_repo = "t8star/MinimaxH3-Dasiwa-10eros-hybird-8steps-turbo"
    lora_turbo_filename = "lightx2v_hybrid-4to8step-Turbo_r48_DasiwaREF2VAHybridV1_curveproj1025_compat_v001-T8.safetensors"
    lora_turbo_path = os.path.join(MODELS_DIR, "loras", lora_turbo_filename)
    if not os.path.exists(lora_turbo_path):
        print(f"Downloading {lora_turbo_filename} via Xet...")
        hf_hub_download(repo_id=lora_turbo_repo, filename=lora_turbo_filename, local_dir=os.path.join(MODELS_DIR, "loras"))

    # --- 3. Character Swap LoRA ---
    lora_char_repo = "akatz-ai/MiniMax-H3-Character-Swap-LoRA"
    lora_char_filename = "h3_character_swap_v1.5.safetensors"
    lora_char_path = os.path.join(MODELS_DIR, "loras", lora_char_filename)
    if not os.path.exists(lora_char_path):
        print(f"Downloading {lora_char_filename} via Xet...")
        hf_hub_download(repo_id=lora_char_repo, filename=lora_char_filename, local_dir=os.path.join(MODELS_DIR, "loras"))

    # --- 4. CLIP ---
    clip_repo = "Comfy-Org/MiniMax-H3"
    clip_filename = "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    clip_dest_dir = os.path.join(MODELS_DIR, "clip")
    clip_path = os.path.join(clip_dest_dir, "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    if not os.path.exists(clip_path):
        print(f"Downloading {clip_filename} via Xet...")
        hf_hub_download(repo_id=clip_repo, filename=clip_filename, local_dir=clip_dest_dir)

    # --- 5. Video VAE ---
    vae_video_repo = "FenomAI/MiniMax-H3"
    vae_video_filename = "vae/minimax_h3_video_vae_fp16.safetensors"
    vae_video_dest_dir = os.path.join(MODELS_DIR, "vae")
    vae_video_path = os.path.join(vae_video_dest_dir, "minimax_h3_video_vae_fp16.safetensors")
    if not os.path.exists(vae_video_path):
        print(f"Downloading {vae_video_filename} via Xet...")
        hf_hub_download(repo_id=vae_video_repo, filename=vae_video_filename, local_dir=vae_video_dest_dir)

    # --- 6. Audio VAE ---
    vae_audio_url = "https://huggingface.co/buckets/HaDenG/MiniMax-H3-bucket/resolve/vae/minimax_h3_audio_vae_fp32.safetensors"
    vae_audio_path = os.path.join(MODELS_DIR, "vae", "minimax_h3_audio_vae_fp32.safetensors")
    try:
        vae_audio_repo = "HaDenG/MiniMax-H3-bucket"
        vae_audio_filename = "vae/minimax_h3_audio_vae_fp32.safetensors"
        if not os.path.exists(vae_audio_path):
            print(f"Downloading {vae_audio_filename} via Xet...")
            hf_hub_download(repo_id=vae_audio_repo, filename=vae_audio_filename, local_dir=os.path.join(MODELS_DIR, "vae"))
    except Exception as e:
        print(f"Xet download failed for Audio VAE, falling back to wget: {e}")
        download_file(vae_audio_url, vae_audio_path)

    # --- 7. Checkpoint (SAM3.1) ---
    sam_repo = "Comfy-Org/sam3.1"
    sam_filename = "checkpoints/sam3.1_multiplex_fp16.safetensors"
    sam_dest_dir = os.path.join(MODELS_DIR, "checkpoints")
    sam_path = os.path.join(sam_dest_dir, "sam3.1_multiplex_fp16.safetensors")
    if not os.path.exists(sam_path):
        print(f"Downloading {sam_filename} via Xet...")
        hf_hub_download(repo_id=sam_repo, filename=sam_filename, local_dir=sam_dest_dir)

    # --- 8. RuminansiArt LoRAs ---
    ruminansi_repo = "RuminansiArt/MinimaxH3Lora"
    ruminansi_loras = [
        "H3_speed_slider_1.1.safetensors",
        "Minimax Cinema Quality.safetensors",
        "Motion_Repair_V2.safetensors",
        "MysticXXX_MMH3-V4.safetensors"
    ]
    
    print("Downloading RuminansiArt LoRAs via Xet...")
    for lora_name in ruminansi_loras:
        dest_path = os.path.join(MODELS_DIR, "loras", lora_name)
        if not os.path.exists(dest_path):
            print(f"Downloading {lora_name}...")
            hf_hub_download(repo_id=ruminansi_repo, filename=lora_name, local_dir=os.path.join(MODELS_DIR, "loras"))

if __name__ == "__main__":
    print("Starting ComfyUI Setup for MiniMax H3 Workflow...")
    
    if not os.path.exists(COMFYUI_DIR):
        print(f"Error: ComfyUI directory not found at {COMFYUI_DIR}.")
        sys.exit(1)

    install_custom_nodes()
    download_models()
    
    print("\n✅ Setup complete!")
