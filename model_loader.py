import torch
import torch.nn as nn
from torchvision import models
import pickle
import os

class ModelLoader:
    def __init__(self, models_dir="../models"):
        self.models_dir = models_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.mobilenet = None
        self.resnet18 = None
        self.resnet50_features = None
        self.svm_classifier = None
        self.scaler = None

        self.blood_groups = ['A+', 'A-', 'AB+', 'AB-', 'B+', 'B-', 'O+', 'O-']

    # -----------------------------------------------------------
    def load_mobilenet(self):
        path = os.path.join(self.models_dir, r"C:\Users\Adeeba Hadis\OneDrive\Desktop\datset_tried_icrz\models\mobilenetv2.pth")
        try:
            model = models.mobilenet_v2(pretrained=False)
            model.classifier[1] = nn.Linear(model.last_channel, 8)
            model.load_state_dict(torch.load(path, map_location=self.device))
            model.to(self.device).eval()
            self.mobilenet = model
            print("✓ MobileNet loaded")
            return True
        except Exception as e:
            print("✗ MobileNet failed:", e)
            return False

    # -----------------------------------------------------------
    def load_resnet18(self):
        path = os.path.join(self.models_dir, r"C:\Users\Adeeba Hadis\OneDrive\Desktop\datset_tried_icrz\models\resnet18_quantized.pth")
        try:
            state = torch.load(path, map_location=self.device)
            model = models.resnet18(pretrained=False)
            model.fc = nn.Linear(model.fc.in_features, 8)
            model.load_state_dict(state, strict=False)
            model.to(self.device).eval()
            self.resnet18 = model
            print("✓ ResNet18 loaded")
            return True
        except Exception as e:
            print("✗ ResNet18 failed:", e)
            return False

    # -----------------------------------------------------------
    def load_resnet50_svm(self):
        feat_path = os.path.join(self.models_dir, "resnet50_features.pth")
        svm_path = os.path.join(self.models_dir, "svm_classifier.pkl")
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")

        if not (os.path.exists(feat_path) and os.path.exists(svm_path) and os.path.exists(scaler_path)):
            print("✗ ResNet50+SVM missing files")
            return False

        try:
            full = models.resnet50(pretrained=False)
            state = torch.load(feat_path, map_location=self.device)
            full.load_state_dict(state, strict=False)

            # Feature extractor model
            self.resnet50_features = nn.Sequential(*list(full.children())[:-1]).to(self.device).eval()

            # Load SVM
            with open(svm_path, "rb") as f:
                self.svm_classifier = pickle.load(f)

            # Load scaler
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)

            print("✓ ResNet50+SVM loaded")
            return True

        except Exception as e:
            print("✗ ResNet50+SVM failed:", e)
            return False

    # -----------------------------------------------------------
    def load_all_models(self):
        self.load_mobilenet()
        self.load_resnet18()
        self.load_resnet50_svm()

    # -----------------------------------------------------------
    def get_available_models(self):
        out = []
        if self.mobilenet: out.append("mobilenet")
        if self.resnet18: out.append("resnet18")
        if self.resnet50_features and self.svm_classifier and self.scaler:
            out.append("resnet50_svm")
        return out
