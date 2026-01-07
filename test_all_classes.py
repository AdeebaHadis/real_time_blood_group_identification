import requests
import os
import glob

print("=" * 60)
print("🧪 Testing New Models - All Blood Groups")
print("=" * 60)

# Auto-find first image in each folder
blood_groups = ['A-', 'A+', 'AB-', 'AB+', 'B-', 'B+', 'O-', 'O+']

correct = 0
total = 0

for blood_group in blood_groups:
    folder_path = f'dataset/{blood_group}'
    
    # Find first BMP/JPG/PNG in folder
    images = glob.glob(f'{folder_path}/*.BMP') + \
             glob.glob(f'{folder_path}/*.bmp') + \
             glob.glob(f'{folder_path}/*.jpg') + \
             glob.glob(f'{folder_path}/*.png')
    
    if images:
        img_path = images[0]  # Use first image found
        
        with open(img_path, 'rb') as f:
            files = {'image': f}
            response = requests.post('http://localhost:5000/predict', files=files)
            
            if response.status_code == 200:
                result = response.json()
                predicted = result.get('blood_group', 'Unknown')
                confidence = result.get('confidence', 0) * 100
                
                match = "✅" if predicted == blood_group else "❌"
                if predicted == blood_group:
                    correct += 1
                total += 1
                
                print(f"{match} True: {blood_group:4s} | Pred: {predicted:4s} | Conf: {confidence:5.1f}%")
            else:
                print(f"❌ API Error for {blood_group}: {response.status_code}")
    else:
        print(f"⚠️  No images found in dataset/{blood_group}")

if total > 0:
    accuracy = (correct / total) * 100
    print("=" * 60)
    print(f"🎯 Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    print("=" * 60)
else:
    print("❌ No images tested!")