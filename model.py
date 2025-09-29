import os
import shutil
from pathlib import Path

def check_huggingface_models():
    """Check HuggingFace models in cache"""
    hf_cache = Path.home() / ".cache" / "huggingface"
    models = []
    
    if hf_cache.exists():
        print(f"🔍 HuggingFace cache directory: {hf_cache}")
        
        # Check transformers cache
        transformers_cache = hf_cache / "transformers"
        if transformers_cache.exists():
            for model_dir in transformers_cache.iterdir():
                if model_dir.is_dir():
                    size = get_directory_size(model_dir)
                    models.append(("HuggingFace Transformers", model_dir.name, model_dir, size))
        
        # Check hub cache
        hub_cache = hf_cache / "hub"
        if hub_cache.exists():
            for model_dir in hub_cache.iterdir():
                if model_dir.is_dir() and model_dir.name.startswith("models--"):
                    model_name = model_dir.name.replace("models--", "").replace("--", "/")
                    size = get_directory_size(model_dir)
                    models.append(("HuggingFace Hub", model_name, model_dir, size))
    
    return models

def check_sentence_transformers():
    """Check Sentence Transformers models"""
    st_cache = Path.home() / ".cache" / "torch" / "sentence_transformers"
    models = []
    
    if st_cache.exists():
        print(f"🔍 Sentence Transformers cache: {st_cache}")
        for model_dir in st_cache.iterdir():
            if model_dir.is_dir():
                size = get_directory_size(model_dir)
                models.append(("Sentence Transformers", model_dir.name, model_dir, size))
    
    return models

def check_torch_models():
    """Check PyTorch hub models"""
    torch_cache = Path.home() / ".cache" / "torch" / "hub"
    models = []
    
    if torch_cache.exists():
        print(f"🔍 PyTorch Hub cache: {torch_cache}")
        for model_dir in torch_cache.iterdir():
            if model_dir.is_dir():
                size = get_directory_size(model_dir)
                models.append(("PyTorch Hub", model_dir.name, model_dir, size))
    
    return models

def check_local_models():
    """Check for models in current project"""
    models = []
    current_dir = Path(".")
    
    # Common model directories
    model_dirs = ["models", "checkpoints", ".models", "downloaded_models"]
    
    for model_dir_name in model_dirs:
        model_dir = current_dir / model_dir_name
        if model_dir.exists():
            print(f"🔍 Local models directory: {model_dir}")
            for item in model_dir.iterdir():
                if item.is_dir():
                    size = get_directory_size(item)
                    models.append(("Local Project", item.name, item, size))
    
    return models

def get_directory_size(path):
    """Calculate directory size in MB"""
    total_size = 0
    try:
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        return total_size / (1024 * 1024)  # Convert to MB
    except:
        return 0

def format_size(size_mb):
    """Format size in human readable format"""
    if size_mb < 1024:
        return f"{size_mb:.1f} MB"
    else:
        return f"{size_mb / 1024:.1f} GB"

def main():
    print("🤖 SCANNING FOR INSTALLED AI MODELS...")
    print("=" * 60)
    
    all_models = []
    
    # Check different model sources
    all_models.extend(check_huggingface_models())
    all_models.extend(check_sentence_transformers())
    all_models.extend(check_torch_models())
    all_models.extend(check_local_models())
    
    if not all_models:
        print("✅ No cached models found!")
        return
    
    print(f"\n📊 FOUND {len(all_models)} MODEL(S):")
    print("-" * 80)
    
    total_size = 0
    for i, (source, name, path, size) in enumerate(all_models, 1):
        total_size += size
        print(f"{i:2d}. [{source}] {name}")
        print(f"    📁 Path: {path}")
        print(f"    💾 Size: {format_size(size)}")
        print()
    
    print("-" * 80)
    print(f"📊 TOTAL DISK USAGE: {format_size(total_size)}")
    
    # Offer deletion options
    print("\n🗑️  DELETION OPTIONS:")
    print("1. Delete specific model")
    print("2. Delete all HuggingFace models")
    print("3. Delete all Sentence Transformers")
    print("4. Delete all PyTorch models")
    print("5. Clean all model caches")
    print("0. Exit without deleting")
    
    choice = input("\nChoose an option (0-5): ").strip()
    
    if choice == "1":
        model_num = input(f"Enter model number to delete (1-{len(all_models)}): ").strip()
        try:
            model_idx = int(model_num) - 1
            if 0 <= model_idx < len(all_models):
                delete_model(all_models[model_idx])
        except ValueError:
            print("❌ Invalid model number!")
    
    elif choice == "2":
        delete_huggingface_cache()
    elif choice == "3":
        delete_sentence_transformers_cache()
    elif choice == "4":
        delete_pytorch_cache()
    elif choice == "5":
        delete_all_caches()
    elif choice == "0":
        print("👋 Exiting without changes.")
    else:
        print("❌ Invalid choice!")

def delete_model(model_info):
    """Delete a specific model"""
    source, name, path, size = model_info
    
    confirm = input(f"⚠️  Delete {name} ({format_size(size)})? [y/N]: ").strip().lower()
    if confirm == 'y':
        try:
            shutil.rmtree(path)
            print(f"✅ Deleted {name}")
        except Exception as e:
            print(f"❌ Error deleting {name}: {e}")
    else:
        print("❌ Deletion cancelled.")

def delete_huggingface_cache():
    """Delete all HuggingFace models"""
    hf_cache = Path.home() / ".cache" / "huggingface"
    if hf_cache.exists():
        confirm = input("⚠️  Delete ALL HuggingFace models? [y/N]: ").strip().lower()
        if confirm == 'y':
            try:
                shutil.rmtree(hf_cache)
                print("✅ Deleted all HuggingFace models")
            except Exception as e:
                print(f"❌ Error: {e}")

def delete_sentence_transformers_cache():
    """Delete Sentence Transformers cache"""
    st_cache = Path.home() / ".cache" / "torch" / "sentence_transformers"
    if st_cache.exists():
        confirm = input("⚠️  Delete ALL Sentence Transformers? [y/N]: ").strip().lower()
        if confirm == 'y':
            try:
                shutil.rmtree(st_cache)
                print("✅ Deleted Sentence Transformers cache")
            except Exception as e:
                print(f"❌ Error: {e}")

def delete_pytorch_cache():
    """Delete PyTorch cache"""
    torch_cache = Path.home() / ".cache" / "torch"
    if torch_cache.exists():
        confirm = input("⚠️  Delete ALL PyTorch models? [y/N]: ").strip().lower()
        if confirm == 'y':
            try:
                shutil.rmtree(torch_cache)
                print("✅ Deleted PyTorch cache")
            except Exception as e:
                print(f"❌ Error: {e}")

def delete_all_caches():
    """Delete all model caches"""
    confirm = input("⚠️  DELETE ALL MODEL CACHES? This cannot be undone! [y/N]: ").strip().lower()
    if confirm == 'y':
        caches = [
            Path.home() / ".cache" / "huggingface",
            Path.home() / ".cache" / "torch",
        ]
        
        for cache_path in caches:
            if cache_path.exists():
                try:
                    shutil.rmtree(cache_path)
                    print(f"✅ Deleted {cache_path}")
                except Exception as e:
                    print(f"❌ Error deleting {cache_path}: {e}")

if __name__ == "__main__":
    main()