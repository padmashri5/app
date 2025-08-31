import os
import pickle
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from verify import SigNet, load_model, transform

def enroll_signature(model_path, signature_image_path, person_name, lookup_path):
    """
    Enroll a reference signature for a person
    
    Args:
        model_path (str): Path to the SigNet model
        signature_image_path (str): Path to the reference signature image
        person_name (str): Name of the person
        lookup_path (str): Path to save/load the lookup pickle file
    
    Returns:
        bool: True if enrollment successful, False otherwise
    """
    
    try:
        # Load model
        model = load_model(model_path)
        if model is None:
            print("Failed to load model")
            return False

        # Check if signature image exists
        if not os.path.exists(signature_image_path):
            print(f"Signature image not found: {signature_image_path}")
            return False

        # Get embedding for the reference signature
        img = Image.open(signature_image_path).convert("RGB")
        x = transform(img).unsqueeze(0)
        with torch.no_grad():
            feat = model(x)
        embedding = feat.cpu().numpy().squeeze()

        # Load existing lookup data or create new
        lookup = {}
        if os.path.exists(lookup_path):
            try:
                with open(lookup_path, "rb") as f:
                    lookup = pickle.load(f)
            except:
                print("Warning: Could not load existing lookup file, creating new one")

        # Add/update the person's signature
        lookup[person_name] = embedding
        
        # Save updated lookup
        os.makedirs(os.path.dirname(lookup_path), exist_ok=True)
        with open(lookup_path, "wb") as f:
            pickle.dump(lookup, f)

        print(f"✅ Successfully enrolled signature for {person_name}")
        print(f"Lookup database now contains {len(lookup)} people")
        return True

    except Exception as e:
        print(f"Error during enrollment: {e}")
        return False

def list_enrolled_people(lookup_path):
    """List all people in the enrollment database"""
    if not os.path.exists(lookup_path):
        print("No enrollment database found")
        return []
    
    try:
        with open(lookup_path, "rb") as f:
            lookup = pickle.load(f)
        
        people = list(lookup.keys())
        print(f"Enrolled people ({len(people)}):")
        for person in people:
            print(f"  - {person}")
        return people
    
    except Exception as e:
        print(f"Error reading enrollment database: {e}")
        return []

def remove_person(lookup_path, person_name):
    """Remove a person from the enrollment database"""
    if not os.path.exists(lookup_path):
        print("No enrollment database found")
        return False
    
    try:
        with open(lookup_path, "rb") as f:
            lookup = pickle.load(f)
        
        if person_name in lookup:
            del lookup[person_name]
            
            with open(lookup_path, "wb") as f:
                pickle.dump(lookup, f)
            
            print(f"✅ Removed {person_name} from database")
            return True
        else:
            print(f"❌ {person_name} not found in database")
            return False
    
    except Exception as e:
        print(f"Error removing person: {e}")
        return False

def batch_enroll_from_folder(model_path, folder_path, lookup_path):
    """
    Enroll multiple signatures from a folder
    Expected filename format: PersonName_signature.jpg
    
    Args:
        model_path (str): Path to the SigNet model
        folder_path (str): Folder containing reference signatures
        lookup_path (str): Path to save the lookup pickle file
    """
    
    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        return
    
    enrolled_count = 0
    failed_count = 0
    
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            # Extract person name from filename
            # Expected format: PersonName_signature.jpg
            base_name = os.path.splitext(filename)[0]
            if '_signature' in base_name:
                person_name = base_name.replace('_signature', '').replace('_', ' ')
            else:
                person_name = base_name.replace('_', ' ')
            
            signature_path = os.path.join(folder_path, filename)
            
            print(f"\nEnrolling {person_name} from {filename}...")
            if enroll_signature(model_path, signature_path, person_name, lookup_path):
                enrolled_count += 1
            else:
                failed_count += 1
    
    print(f"\n=== Batch Enrollment Complete ===")
    print(f"Successfully enrolled: {enrolled_count}")
    print(f"Failed: {failed_count}")

if __name__ == "__main__":
    import sys
    
    MODEL_PATH = "models/signet.pth"
    LOOKUP_PATH = "models/signature_lookup.pkl"
    
    if len(sys.argv) < 2:
        print("Signature Enrollment Tool")
        print("Usage:")
        print("  python enrollment.py enroll <signature_image> <person_name>")
        print("  python enrollment.py batch <folder_path>")
        print("  python enrollment.py list")
        print("  python enrollment.py remove <person_name>")
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "enroll":
        if len(sys.argv) < 4:
            print("Usage: python enrollment.py enroll <signature_image> <person_name>")
            sys.exit(1)
        signature_path = sys.argv[2]
        person_name = sys.argv[3]
        enroll_signature(MODEL_PATH, signature_path, person_name, LOOKUP_PATH)
    
    elif command == "batch":
        if len(sys.argv) < 3:
            print("Usage: python enrollment.py batch <folder_path>")
            sys.exit(1)
        folder_path = sys.argv[2]
        batch_enroll_from_folder(MODEL_PATH, folder_path, LOOKUP_PATH)
    
    elif command == "list":
        list_enrolled_people(LOOKUP_PATH)
    
    elif command == "remove":
        if len(sys.argv) < 3:
            print("Usage: python enrollment.py remove <person_name>")
            sys.exit(1)
        person_name = sys.argv[2]
        remove_person(LOOKUP_PATH, person_name)
    
    else:
        print(f"Unknown command: {command}")
        print("Available commands: enroll, batch, list, remove")