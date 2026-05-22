import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import requests
from io import BytesIO

# ─── STEP 1: Load a pre-trained image classifier ───
# ResNet18 is a classic model trained on ImageNet (1000 categories)
# We're using it as a stand-in for a medical classifier
# In a real scenario this would be a model trained on X-rays
print("Loading model...")
model = models.resnet18(pretrained=True)
model.eval()  # eval mode = not training, just predicting

# ─── STEP 2: Load ImageNet labels so we know what the model is saying ───
labels_url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
import urllib.request
labels = urllib.request.urlopen(labels_url).read().decode().strip().split('\n')

# ─── STEP 3: Prepare image transformation pipeline ───
# Models need images in a specific format — this converts any image to that format
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

# ─── STEP 4: Load a test image ───
# Using a public domain chest X-ray image
image_url = "https://upload.wikimedia.org/wikipedia/commons/6/6e/Chest_X-ray_in_influenza_and_Haemophilus_influenzae.jpg"
response = requests.get(image_url, headers={"User-Agent": "Mozilla/5.0"})
original_image = Image.open("xray.jpg").convert('RGB')

# Convert to tensor (the pixel grid format the model understands)
input_tensor = transform(original_image).unsqueeze(0)
input_tensor.requires_grad = True  # needed for FGSM    

# ─── STEP 5: Get original prediction ───
output = model(input_tensor)
pred_idx = output.argmax().item()
confidence = torch.softmax(output, dim=1)[0][pred_idx].item()
print(f"\nORIGINAL IMAGE:")
print(f"Diagnosis: {labels[pred_idx]}")
print(f"Confidence: {confidence:.1%}")

# ─── STEP 6: FGSM Attack ───
# Calculate loss — how wrong is the model on the original prediction?
loss = torch.nn.CrossEntropyLoss()
target = torch.tensor([pred_idx])
cost = loss(output, target)

# Backpropagate — figure out which direction to nudge each pixel
model.zero_grad()
cost.backward()

# Create the perturbation — tiny nudge in the direction that maximises error
epsilon = 0.02  # how strong the attack is (0.02 = nearly invisible)
perturbation = epsilon * input_tensor.grad.sign()
attacked_tensor = input_tensor + perturbation

# ─── STEP 7: Get prediction on attacked image ───
with torch.no_grad():
    attacked_output = model(attacked_tensor)
    attacked_idx = attacked_output.argmax().item()
    attacked_confidence = torch.softmax(attacked_output, dim=1)[0][attacked_idx].item()

print(f"\nATTACKED IMAGE:")
print(f"Diagnosis: {labels[attacked_idx]}")
print(f"Confidence: {attacked_confidence:.1%}")

# ─── STEP 8: Show both images side by side ───
def tensor_to_image(tensor):
    img = tensor.squeeze().detach().numpy().transpose(1, 2, 0)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    return np.clip(img, 0, 1)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(tensor_to_image(input_tensor))
axes[0].set_title(f'ORIGINAL\n{labels[pred_idx]}\n{confidence:.1%} confident')
axes[1].imshow(tensor_to_image(attacked_tensor))
axes[1].set_title(f'AFTER ATTACK\n{labels[attacked_idx]}\n{attacked_confidence:.1%} confident')
plt.suptitle('Adversarial Attack Demo — Imperceptible pixel changes, different diagnosis')
plt.tight_layout()
plt.savefig('attack_result.png')
plt.show()
print("\nResult saved to attack_result.png")