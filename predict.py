# predict.py
import time
import torch
import torch.nn.functional as F
import numpy as np

# Try to import visualization helpers (optional). If missing, code will continue without visuals.
try:
    from viz import create_all_visualizations
    _HAS_VIZ = True
except Exception:
    _HAS_VIZ = False


class BloodGroupPredictor:
    def __init__(self, loader):
        """
        loader: instance of ModelLoader
        """
        self.loader = loader
        self.device = loader.device

        # model handles (may be None)
        self.mobilenet = loader.mobilenet
        self.resnet18 = loader.resnet18
        self.resnet50_features = loader.resnet50_features
        self.svm = loader.svm_classifier
        self.scaler = loader.scaler

        # canonical label order (must match training)
        self.blood_groups = loader.blood_groups

        # ensemble weights (adjust as needed)
        self.weights = {
            "mobilenet": 0.5 if self.mobilenet is not None else 0.0,
            "resnet18": 0.5 if self.resnet18 is not None else 0.0,
            "resnet50_svm": 0.0  # keep 0 by default until you have a real SVM
        }

        # temperature for ensemble final softmax
        self.temperature = 1.0

        # optional TTA (safe - just identity by default)
        self.tta = [lambda x: x]

    # ---------- helper: safe softmax -> python dict ----------
    def _probs_to_dict(self, probs):
        """
        Accepts torch.Tensor (1,C) or numpy array and returns dict mapping label->float
        """
        if probs is None:
            return {lbl: 0.0 for lbl in self.blood_groups}

        # convert to numpy 1D array
        if isinstance(probs, torch.Tensor):
            probs_np = probs.detach().cpu().numpy().flatten()
        elif isinstance(probs, np.ndarray):
            probs_np = probs.flatten()
        else:
            # unknown type
            try:
                probs_np = np.array(probs).flatten()
            except Exception:
                return {lbl: 0.0 for lbl in self.blood_groups}

        # ensure length match
        if probs_np.size != len(self.blood_groups):
            # try to pad/truncate safely
            arr = np.zeros(len(self.blood_groups), dtype=float)
            arr[:min(len(arr), probs_np.size)] = probs_np[:min(len(arr), probs_np.size)]
            probs_np = arr

        return {lbl: float(probs_np[i]) for i, lbl in enumerate(self.blood_groups)}

    # ---------- predict for standard CNN (mobilenet/resnet18) ----------
    def _predict_cnn(self, model, img_tensor):
        """
        Returns: (probs_tensor_cpu (1,C), info_dict)
        info_dict contains 'blood_group' and 'confidence'
        """
        if model is None:
            return None, None

        model.eval()
        try:
            with torch.no_grad():
                outputs = []
                for aug in self.tta:
                    t = aug(img_tensor.to(self.device))
                    out = model(t)
                    probs = F.softmax(out, dim=1)
                    outputs.append(probs.cpu())
                # average outputs (stack shape: N,1,C) -> mean over N
                avg = torch.mean(torch.stack(outputs), dim=0)
        except Exception:
            return None, None

        # avg is (1,C) on cpu
        max_idx = int(torch.argmax(avg, dim=1).item())
        info = {
            "blood_group": self.blood_groups[max_idx],
            "confidence": float(avg[0, max_idx].item())
        }
        return avg, info

    # ---------- predict for resnet50 + sklearn SVM ----------
    def _predict_resnet50_svm(self, img_tensor):
        """
        Extract features using resnet50_features, scale with scaler, predict with SVM.
        Returns: (probs_tensor_cpu (1,C), info_dict)
        """
        if self.resnet50_features is None or self.svm is None or self.scaler is None:
            return None, None

        self.resnet50_features.eval()
        try:
            with torch.no_grad():
                feat = self.resnet50_features(img_tensor.to(self.device))
                feat = feat.view(feat.size(0), -1).cpu().numpy()  # (1, D)
        except Exception:
            return None, None

        # scale
        try:
            scaled = self.scaler.transform(feat)
        except Exception:
            scaled = feat

        try:
            # Preferred: predict_proba
            if hasattr(self.svm, "predict_proba"):
                prob_arr = self.svm.predict_proba(scaled)  # shape (1, C_svm)
                svm_classes = list(getattr(self.svm, "classes_", range(prob_arr.shape[1])))
                probs = np.zeros((1, len(self.blood_groups)), dtype=float)
                for i, cls in enumerate(svm_classes):
                    try:
                        if isinstance(cls, str):
                            if cls in self.blood_groups:
                                j = self.blood_groups.index(cls)
                                probs[0, j] = prob_arr[0, i]
                        else:
                            j = int(cls)
                            if 0 <= j < len(self.blood_groups):
                                probs[0, j] = prob_arr[0, i]
                    except Exception:
                        continue
                probs_tensor = torch.from_numpy(probs).float()

            # Fallback: decision_function -> softmax
            elif hasattr(self.svm, "decision_function"):
                df = self.svm.decision_function(scaled)
                if df.ndim == 1:
                    df = df.reshape(1, -1)
                df_soft = np.exp(df - np.max(df, axis=1, keepdims=True))
                df_soft = df_soft / np.sum(df_soft, axis=1, keepdims=True)
                svm_classes = list(getattr(self.svm, "classes_", range(df.shape[1])))
                probs = np.zeros((1, len(self.blood_groups)), dtype=float)
                for i, cls in enumerate(svm_classes):
                    try:
                        if isinstance(cls, str):
                            if cls in self.blood_groups:
                                j = self.blood_groups.index(cls)
                                probs[0, j] = df_soft[0, i]
                        else:
                            j = int(cls)
                            if 0 <= j < len(self.blood_groups):
                                probs[0, j] = df_soft[0, i]
                    except Exception:
                        continue
                probs_tensor = torch.from_numpy(probs).float()

            # Final fallback: predict() -> one-hot
            else:
                pred = self.svm.predict(scaled)[0]
                probs = np.zeros((1, len(self.blood_groups)), dtype=float)
                if isinstance(pred, str):
                    if pred in self.blood_groups:
                        probs[0, self.blood_groups.index(pred)] = 1.0
                else:
                    idx = int(pred)
                    if 0 <= idx < len(self.blood_groups):
                        probs[0, idx] = 1.0
                probs_tensor = torch.from_numpy(probs).float()

        except Exception:
            return None, None

        max_idx = int(torch.argmax(probs_tensor, dim=1).item())
        info = {
            "blood_group": self.blood_groups[max_idx],
            "confidence": float(probs_tensor[0, max_idx].item())
        }
        return probs_tensor, info

    # ---------- main predict (ensemble + per-model outputs) ----------
    def predict(self, img_tensor, raw_pil_image=None, save_visuals=True):
        """
        Input:
          - img_tensor: (1,C,H,W) preprocessed to match model training
          - raw_pil_image: optional PIL.Image (RGB) copy of original input used for visualizations
          - save_visuals: if True and viz module available, create visualizations and add 'visualizations' key to result

        Returns: dict with final ensemble prediction and per-model details
        """

        # Prepare placeholders
        per_model = {"mobilenet": None, "resnet18": None, "resnet50_svm": None}
        final_probs = torch.zeros(1, len(self.blood_groups))

        # --- mobilenet ---
        mp_probs, mp_info = self._predict_cnn(self.mobilenet, img_tensor)
        if mp_probs is not None:
            per_model["mobilenet"] = {
                "blood_group": mp_info["blood_group"],
                "confidence": mp_info["confidence"],
                "probs": self._probs_to_dict(mp_probs)
            }
            try:
                final_probs += mp_probs * float(self.weights.get("mobilenet", 0.0))
            except Exception:
                final_probs += torch.from_numpy(mp_probs.detach().cpu().numpy()).float() * float(self.weights.get("mobilenet", 0.0))

        # --- resnet18 ---
        r18_probs, r18_info = self._predict_cnn(self.resnet18, img_tensor)
        if r18_probs is not None:
            per_model["resnet18"] = {
                "blood_group": r18_info["blood_group"],
                "confidence": r18_info["confidence"],
                "probs": self._probs_to_dict(r18_probs)
            }
            try:
                final_probs += r18_probs * float(self.weights.get("resnet18", 0.0))
            except Exception:
                final_probs += torch.from_numpy(r18_probs.detach().cpu().numpy()).float() * float(self.weights.get("resnet18", 0.0))

        # --- resnet50 + svm ---
        svm_probs, svm_info = self._predict_resnet50_svm(img_tensor)
        if svm_probs is not None:
            per_model["resnet50_svm"] = {
                "blood_group": svm_info["blood_group"],
                "confidence": svm_info["confidence"],
                "probs": self._probs_to_dict(svm_probs)
            }
            try:
                final_probs += svm_probs * float(self.weights.get("resnet50_svm", 0.0))
            except Exception:
                final_probs += torch.from_numpy(svm_probs.detach().cpu().numpy()).float() * float(self.weights.get("resnet50_svm", 0.0))

        # Count how many models produced output
        num_models_used = sum(1 for v in per_model.values() if v is not None)

        # If no models used, return failure
        if num_models_used == 0:
            return {
                "final_prediction": None,
                "confidence": None,
                "num_models_used": 0,
                "models": per_model
            }

        # If final_probs contains zeros (e.g., because weights were all zero), fall back to average of available
        if torch.all(final_probs == 0):
            available = []
            for p in (mp_probs, r18_probs, svm_probs):
                if p is not None:
                    if isinstance(p, torch.Tensor):
                        available.append(p)
                    else:
                        available.append(torch.from_numpy(np.array(p)).float())
            if available:
                final_probs = torch.mean(torch.stack(available), dim=0)
            else:
                return {
                    "final_prediction": None,
                    "confidence": None,
                    "num_models_used": num_models_used,
                    "models": per_model
                }

        # Temperature scaling and final softmax
        final_probs = F.softmax(final_probs / max(self.temperature, 1e-6), dim=1)
        final_idx = int(torch.argmax(final_probs, dim=1).item())
        final_conf = float(final_probs[0, final_idx].item())

        result = {
            "final_prediction": self.blood_groups[final_idx],
            "confidence": final_conf,
            "num_models_used": num_models_used,
            "models": per_model
        }

        # Create visualizations if requested and viz module is available
        if save_visuals and raw_pil_image is not None and _HAS_VIZ:
            try:
                ts = str(int(time.time()))
                models_dict = {
                    "mobilenet": self.mobilenet,
                    "resnet18": self.resnet18,
                    "resnet50_features": self.resnet50_features
                }
                vis = create_all_visualizations(raw_pil_image, img_tensor, models_dict, out_root=None, prefix=ts)
                result['visualizations'] = vis
            except Exception as e:
                # non-fatal: log into result so caller sees the error
                result['visualizations'] = {"error": f"Visualization failed: {str(e)}"}

        return result
