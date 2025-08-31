import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import os
import sys
import pickle
import torchvision.transforms as transforms

# Define SigNet model
class SigNet(nn.Module):
    def __init__(self):
        super(SigNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 96, kernel_size=11, stride=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(96, 256, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 5 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(1024, 128)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 256 * 5 * 7)
        x = self.classifier(x)
        return x

# Configuration - Update these paths as needed
MODEL_PATH = "models/signet.pth"  # Updated path
LOOKUP_PATH = "models/signature_lookup.pkl"  # Updated path

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((170, 242)),
    transforms.CenterCrop((150, 220)),
    transforms.ToTensor()
])

def load_model(model_path=MODEL_PATH):
    """Load the SigNet model"""
    try:
        if not os.path.exists(model_path):
            print(f"Warning: Model file not found at {model_path}")
            return None
            
        saved = torch.load(model_path, map_location="cpu")
        state_dict = saved[0] if isinstance(saved, (list, tuple)) else saved
        model = SigNet()
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def get_embedding(model, image_path):
    """Get embedding vector for a signature image"""
    try:
        img = Image.open(image_path).convert("RGB")
        x = transform(img).unsqueeze(0)
        with torch.no_grad():
            feat = model(x)
        return feat.cpu().numpy().squeeze()
    except Exception as e:
        print(f"Error getting embedding: {e}")
        return None

def get_lookup_data(lookup_path=LOOKUP_PATH):
    """Load the signature lookup data"""
    try:
        if not os.path.exists(lookup_path):
            print(f"Warning: Lookup file not found at {lookup_path}")
            return {}
        
        with open(lookup_path, "rb") as f:
            lookup = pickle.load(f)
        return lookup
    except Exception as e:
        print(f"Error loading lookup data: {e}")
        return {}

def verify_signature(test_image_path, claimed_name, threshold=0.6, model_path=MODEL_PATH, lookup_path=LOOKUP_PATH):
    """
    Verify a signature against a reference
    
    Args:
        test_image_path (str): Path to the test signature image
        claimed_name (str): Name of the person who allegedly signed
        threshold (float): Distance threshold for verification
        model_path (str): Path to the SigNet model
        lookup_path (str): Path to the lookup pickle file
    
    Returns:
        tuple: (is_verified, distance, message)
    """
    
    # Check if model exists
    if not os.path.exists(model_path):
        return False, None, f"Model not found at {model_path}. Please ensure the model file exists."

    # Check if lookup exists
    if not os.path.exists(lookup_path):
        return False, None, f"Lookup file not found at {lookup_path}. Please run enrollment first."

    try:
        # Load model
        model = load_model(model_path)
        if model is None:
            return False, None, "Failed to load model"

        # Load lookup data
        lookup = get_lookup_data(lookup_path)
        if not lookup:
            return False, None, "Failed to load lookup data"

        # Check if claimed name exists in lookup
        if claimed_name not in lookup:
            available_names = list(lookup.keys())
            return False, None, f"'{claimed_name}' not found in database. Available names: {available_names}"

        # Get reference embedding
        ref_emb = lookup[claimed_name]
        
        # Get test signature embedding
        test_emb = get_embedding(model, test_image_path)
        if test_emb is None:
            return False, None, "Failed to process test signature"

        # Calculate Euclidean distance
        dist = np.linalg.norm(test_emb - ref_emb)
        
        # Verify against threshold
        if dist < threshold:
            message = f"✅ VERIFIED: {claimed_name} (distance {dist:.4f} < {threshold})"
            return True, float(dist), message
        else:
            message = f"❌ REJECTED: {claimed_name} (distance {dist:.4f} >= {threshold})"
            return False, float(dist), message

    except Exception as e:
        return False, None, f"Verification error: {str(e)}"

def verify(test_image_path, claimed_name=None, threshold=0.6):
    """
    Legacy function for backward compatibility
    
    Args:
        test_image_path (str): Path to test signature
        claimed_name (str): Optional claimed name
        threshold (float): Verification threshold
    
    Returns:
        bool: True if verified, False otherwise
    """
    if claimed_name is None:
        # If no name provided, try to extract from filename or return False
        print("No claimed name provided for verification")
        return False
    
    is_verified, distance, message = verify_signature(test_image_path, claimed_name, threshold)
    print(message)
    return is_verified

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python verify.py <test_signature.png> <ClaimedCounterpartyName> [threshold]")
        sys.exit(1)
    test_img = sys.argv[1]
    claimed = sys.argv[2]
    thresh = float(sys.argv[3]) if len(sys.argv) >= 4 else 0.6
    verify(test_img, claimed, threshold=thresh)